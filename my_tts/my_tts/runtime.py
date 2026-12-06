"""Checkpoint loading and runtime assembly shared by serving and export.

Why this module exists
----------------------
A checkpoint is untrusted input: it may have been trained with a different
architecture, a different vocabulary, or a different mel layout.  Loading such a
state dict with ``strict=True`` produces an error that names one tensor; loading
it with ``strict=False`` produces a model that runs and returns garbage.  Both
are unacceptable at a service boundary, so every mismatch is checked here
against an explicit, human-readable inventory.

Checkpoint layout (written by the training entry points)::

    {
        "kind": "acoustic" | "vocoder",
        "config": {...},            # validated dataclass as a mapping
        "model": {...},             # state dict
        "meta": {
            "sample_rate": int,
            "n_mels": int,
            "hop_length": int,
            "vocab_size": int,
            "n_languages": int,
            "vocabulary": str,      # path or fingerprint label, informational
        },
    }
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn

from my_tts.frontend import BilingualTextFrontend, PhonemeVocabulary
from my_tts.interfaces import Language
from my_tts.models import (
    FastSpeech2,
    FastSpeech2Config,
    HiFiGANConfig,
    HiFiGANGenerator,
    StreamingHiFiGANVocoder,
)
from my_tts.pipeline import TTSPipeline
from my_tts.utils.config import load_config

LOGGER = logging.getLogger("my_tts.runtime")

CHECKPOINT_KINDS = ("acoustic", "vocoder")


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be used with the configured runtime."""


def _torch_load(path: Path) -> Mapping[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # corrupt file, unsupported pickle, missing key
        raise CheckpointError(f"Cannot read checkpoint {path}: {error}") from error
    if not isinstance(payload, Mapping):
        raise CheckpointError(f"Checkpoint {path} must contain a mapping.")
    return payload


def load_acoustic_checkpoint(
    path: str | Path,
    *,
    expected_meta: Mapping[str, Any] | None = None,
) -> tuple[FastSpeech2, Mapping[str, Any]]:
    """Rebuild a FastSpeech2 from its checkpoint and verify layout consistency."""

    checkpoint = Path(path)
    payload = _torch_load(checkpoint)
    if payload.get("kind") != "acoustic":
        raise CheckpointError(
            f"{checkpoint} is not an acoustic checkpoint (kind={payload.get('kind')!r})."
        )
    config_raw = payload.get("config")
    state = payload.get("model")
    if not isinstance(config_raw, Mapping) or not isinstance(state, Mapping):
        raise CheckpointError(f"{checkpoint} is missing its config or state dict.")
    config = FastSpeech2Config(**dict(config_raw))
    model = FastSpeech2(config)
    _load_state_dict(model, state, checkpoint)

    meta = payload.get("meta", {})
    if not isinstance(meta, Mapping):
        raise CheckpointError(f"{checkpoint} has a malformed meta section.")
    if int(meta.get("vocab_size", config.vocab_size)) != config.vocab_size:
        raise CheckpointError("Checkpoint meta and config disagree on vocab_size.")
    if int(meta.get("n_languages", config.n_languages)) != len(Language):
        raise CheckpointError("Checkpoint language inventory is not ZH/EN/BOUNDARY.")
    merged = {"vocab_size": config.vocab_size, "n_mels": config.n_mels, **meta}
    for key, value in (expected_meta or {}).items():
        if key in merged and merged[key] != value:
            raise CheckpointError(
                f"Checkpoint {key}={merged[key]!r} does not match the runtime "
                f"expectation {value!r}."
            )
    return model, merged


def load_vocoder_checkpoint(
    path: str | Path,
    *,
    expected_sample_rate: int | None = None,
    expected_n_mels: int | None = None,
) -> tuple[StreamingHiFiGANVocoder, Mapping[str, Any]]:
    """Rebuild the generator and wrap it in the streaming vocoder contract."""

    checkpoint = Path(path)
    payload = _torch_load(checkpoint)
    if payload.get("kind") != "vocoder":
        raise CheckpointError(
            f"{checkpoint} is not a vocoder checkpoint (kind={payload.get('kind')!r})."
        )
    config_raw = payload.get("config")
    state = payload.get("model")
    if not isinstance(config_raw, Mapping) or not isinstance(state, Mapping):
        raise CheckpointError(f"{checkpoint} is missing its config or state dict.")
    config = HiFiGANConfig(**typed_vocoder_config(config_raw))
    generator = HiFiGANGenerator(config)
    _load_state_dict(generator, state, checkpoint)

    meta = payload.get("meta", {})
    if not isinstance(meta, Mapping):
        raise CheckpointError(f"{checkpoint} has a malformed meta section.")
    sample_rate = int(meta.get("sample_rate", expected_sample_rate or 0))
    if expected_sample_rate is not None and sample_rate != expected_sample_rate:
        # A generator only knows frames; serving it at the wrong rate plays the
        # utterance at the wrong speed and pitch.
        raise CheckpointError(
            f"Vocoder was trained at {sample_rate} Hz but the runtime expects "
            f"{expected_sample_rate} Hz."
        )
    if expected_n_mels is not None and config.n_mels != expected_n_mels:
        raise CheckpointError(
            f"Vocoder expects {config.n_mels} mel bins but the runtime produces "
            f"{expected_n_mels}."
        )
    if int(meta.get("hop_length", config.hop_length)) != config.hop_length:
        raise CheckpointError("Checkpoint meta and config disagree on hop_length.")
    if len(config.resblock_kernel_sizes) == 1:
        # A self-describing checkpoint from the one-branch-per-stage generator
        # loads fine, because its own config matches its own weights.  It is not
        # equivalent to the published vocoder, though: MRF is reduced to a single
        # residual block.  Serving it silently would make a quality regression
        # look like a normal deployment.
        LOGGER.warning(
            "Vocoder %s uses a single-branch residual layout, not HiFi-GAN V1's "
            "parallel multi-kernel MRF; output quality is lower than the "
            "architecture allows. Retrain with several resblock_kernel_sizes to "
            "remove this warning.",
            path,
        )
    vocoder = StreamingHiFiGANVocoder(generator, sample_rate=sample_rate or 22050)
    return vocoder, {"sample_rate": sample_rate, "hop_length": config.hop_length, **meta}


def typed_vocoder_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Restore tuples that YAML/JSON round-tripping turned into lists.

    ``HiFiGANConfig`` compares tuple lengths and iterates them with
    ``zip(..., strict=True)``; a list would still validate, but keeping the
    declared types makes checkpoint inspection and equality checks reliable.

    ``resblock_dilations`` accepts both shapes the format has used: a single
    tuple shared by every MRF branch (``(1, 3, 5)``) and one tuple per branch
    (``((1, 3, 5), (1, 3, 5), (1, 3, 5))``).  Checkpoints written before the
    branch axis was made explicit stored the second form with exactly one entry
    per stage, so both must keep loading.
    """

    payload = dict(raw)
    for key in ("upsample_rates", "upsample_kernel_sizes", "resblock_kernel_sizes"):
        if key in payload:
            payload[key] = tuple(int(value) for value in payload[key])
    dilations = payload.get("resblock_dilations", ())
    if dilations and all(isinstance(item, int) for item in dilations):
        payload["resblock_dilations"] = tuple(int(item) for item in dilations)
    else:
        payload["resblock_dilations"] = tuple(
            tuple(int(v) for v in item) for item in dilations
        )
    payload.setdefault("discriminator_periods", (2, 3, 5, 7, 11))
    payload["discriminator_periods"] = tuple(
        int(value) for value in payload["discriminator_periods"]
    )
    return payload


def _load_state_dict(model: nn.Module, state: Mapping[str, Any], path: Path) -> None:
    """Load with an explicit diff so a mismatch names every offending tensor."""

    own = model.state_dict()
    missing = sorted(set(own) - set(state))
    unexpected = sorted(set(state) - set(own))
    mismatched = sorted(
        key for key in set(own) & set(state) if tuple(own[key].shape) != tuple(state[key].shape)
    )
    if missing or unexpected or mismatched:
        # A state-dict diff alone reads as a bug in the caller.  The common cause
        # is an architecture change (for the generator: the MRF branch axis),
        # and the actionable statement is "these weights are not this model",
        # followed by the diff for whoever has to decide what to do.
        hint = ""
        if any(key.startswith("residual_fusions.") for key in missing):
            hint = (
                " The residual (MRF) branch layout changed: every upsampling stage now "
                "runs all resblock_kernel_sizes branches, so checkpoints written by the "
                "one-branch-per-stage generator must be retrained."
            )
        raise CheckpointError(
            f"Checkpoint {path} does not match the architecture: "
            f"missing={missing[:5]}{'...' if len(missing) > 5 else ''} "
            f"unexpected={unexpected[:5]}{'...' if len(unexpected) > 5 else ''} "
            f"shape_mismatch={mismatched[:5]}{'...' if len(mismatched) > 5 else ''}.{hint}"
        )
    model.load_state_dict(dict(state), strict=True)


def load_vocabulary(path: str | Path, *, vocab_size: int | None = None) -> PhonemeVocabulary:
    """Load ``phoneme2id.json`` and verify the embedding can represent it."""

    vocabulary = PhonemeVocabulary.load(path)
    ids = list(vocabulary.phoneme2id.values())
    if not ids:
        raise CheckpointError(f"Vocabulary {path} contains no entries.")
    largest = max(ids)
    if largest != len(ids) - 1:
        # Gaps would make ``from_symbols`` ordering and counts disagree with the
        # stored IDs, which silently shifts every embedding after the gap.
        raise CheckpointError(
            f"Vocabulary {path} IDs must be contiguous from 0; largest ID is "
            f"{largest} for {len(ids)} entries."
        )
    if vocab_size is not None and largest >= vocab_size:
        raise CheckpointError(
            f"acoustic.vocab_size={vocab_size} cannot represent vocabulary ID "
            f"{largest}; set it to at least {len(ids)}."
        )
    return vocabulary


def checkpoint_meta(
    *,
    sample_rate: int,
    n_mels: int,
    hop_length: int,
    vocab_size: int,
    vocabulary: str | Path | None = None,
) -> dict[str, Any]:
    """Build the ``meta`` block written next to a state dict."""

    payload: dict[str, Any] = {
        "sample_rate": int(sample_rate),
        "n_mels": int(n_mels),
        "hop_length": int(hop_length),
        "vocab_size": int(vocab_size),
        "n_languages": len(Language),
    }
    if vocabulary is not None:
        payload["vocabulary"] = str(vocabulary)
    return payload


def save_checkpoint(
    path: str | Path,
    *,
    kind: str,
    model: nn.Module,
    config: Any,
    meta: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write a self-describing checkpoint for either model."""

    if kind not in CHECKPOINT_KINDS:
        raise ValueError(f"kind must be one of {CHECKPOINT_KINDS}.")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    payload: dict[str, Any] = {
        "kind": kind,
        "config": asdict(config),
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "meta": dict(meta),
    }
    if extra:
        payload.update(dict(extra))
    torch.save(payload, temporary)
    temporary.replace(output)
    return output


def vocabulary_fingerprint(vocabulary: PhonemeVocabulary) -> str:
    """Stable digest of the symbol→ID mapping, for cache and checkpoint audits."""

    payload = "\n".join(
        f"{symbol}\t{index}"
        for symbol, index in sorted(vocabulary.phoneme2id.items(), key=lambda item: item[1])
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class RuntimeBundle:
    """Fully assembled components: frontend, acoustic model, vocoder, pipeline."""

    def __init__(
        self,
        *,
        frontend: BilingualTextFrontend,
        acoustic_model: FastSpeech2,
        vocoder: StreamingHiFiGANVocoder,
        chunk_frames: int,
        overlap_frames: int,
        device: torch.device,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.frontend = frontend
        self.acoustic_model = acoustic_model
        self.vocoder = vocoder
        self.chunk_frames = chunk_frames
        self.overlap_frames = overlap_frames
        self.device = device
        # What the checkpoints actually declare, as opposed to what the audio
        # configuration asks for.  Benchmarks and health reporting echo this so a
        # latency number can be traced back to the weights that produced it.
        self.metadata: dict[str, Any] = dict(metadata or {})

    @property
    def sample_rate(self) -> int:
        return self.vocoder.sample_rate

    @property
    def hop_length(self) -> int:
        """Frame hop of the loaded generator, in samples."""

        hop = self.metadata.get("hop_length")
        return int(hop) if hop is not None else 0

    def pipeline_factory(self) -> Callable[[], TTSPipeline]:
        """Build fresh pipelines all sharing this bundle's weights."""

        def factory() -> TTSPipeline:
            return TTSPipeline(
                self.frontend,
                self.acoustic_model,
                self.vocoder,
                chunk_frames=self.chunk_frames,
                overlap_frames=self.overlap_frames,
            )

        return factory

    def to_eval(self) -> "RuntimeBundle":
        self.acoustic_model.eval()
        return self


def build_runtime(
    *,
    acoustic_checkpoint: str | Path,
    vocoder_checkpoint: str | Path,
    vocab_path: str | Path,
    config_path: str | Path,
    device: str = "cpu",
) -> RuntimeBundle:
    """Load both checkpoints plus the vocabulary and verify they agree.

    The mel layout is the contract shared by three parties (feature extraction,
    the acoustic model, and the generator).  It is checked across all of them
    here so a mismatch fails at start-up instead of producing noise on the first
    request.
    """

    app_config = load_config(config_path)
    resolved = torch.device(device)
    acoustic_model, acoustic_meta = load_acoustic_checkpoint(acoustic_checkpoint)
    vocabulary = load_vocabulary(vocab_path, vocab_size=int(acoustic_meta["vocab_size"]))
    vocoder, vocoder_meta = load_vocoder_checkpoint(
        vocoder_checkpoint,
        expected_sample_rate=app_config.audio.sample_rate,
        expected_n_mels=app_config.audio.n_mels,
    )
    if int(acoustic_meta["n_mels"]) != app_config.audio.n_mels:
        raise CheckpointError(
            f"Acoustic model outputs {acoustic_meta['n_mels']} mel bins but the audio "
            f"configuration expects {app_config.audio.n_mels}."
        )
    if app_config.audio.hop_length > 0 and int(vocoder_meta["hop_length"]) != app_config.audio.hop_length:
        LOGGER.warning(
            "Vocoder hop_length=%s differs from audio.hop_length=%s; the audio "
            "configuration no longer describes the generator.",
            vocoder_meta["hop_length"],
            app_config.audio.hop_length,
        )

    acoustic_model.to(resolved).eval()
    # One generator instance is shared by every worker pipeline, so it must be
    # moved once here rather than per pipeline construction.
    vocoder.to(resolved)

    frontend = BilingualTextFrontend(vocabulary)
    return RuntimeBundle(
        frontend=frontend,
        acoustic_model=acoustic_model,
        vocoder=vocoder,
        chunk_frames=app_config.streaming.chunk_frames,
        overlap_frames=app_config.streaming.overlap_frames,
        device=resolved,
        metadata={
            "sample_rate": int(vocoder_meta["sample_rate"]),
            "hop_length": int(vocoder_meta["hop_length"]),
            "n_mels": int(acoustic_meta["n_mels"]),
            "vocab_size": int(acoustic_meta["vocab_size"]),
            "device": str(resolved),
            "checkpoints": {
                "acoustic": str(Path(acoustic_checkpoint)),
                "vocoder": str(Path(vocoder_checkpoint)),
            },
        },
    )
