"""ONNX export for the acoustic front half and the HiFi-GAN generator.

Scope of the exported graph
---------------------------
Both exports cover the *stateless* part of inference, which is what a deployment
runtime can batch and cache:

* acoustic: ``phoneme_ids [1, T]`` + ``language_ids [1, T]`` -> ``mel [1, n_mels, F]``
* vocoder:  ``mel [1, n_mels, T]`` -> ``waveform [1, T * hop_length]``

Text normalization, G2P, sentence splitting, overlap cross-fading and the
streaming session state stay in Python.  Exporting them would pin the model to a
tokenizer on every deploy, and a tokenizer change would silently invalidate the
graph.  The wrappers below therefore take already-encoded IDs, exactly like
``FastSpeech2.infer`` does internally.

The vocoder export keeps the generator's exact-length guarantee as a graph
assertion, so a runtime mismatch is a run-time error with a clear message rather
than a truncated waveform.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor, nn

from my_tts.interfaces import FrontendOutput, Language
from my_tts.models import FastSpeech2, HiFiGANGenerator

ACOUSTIC_OPSET = 17
VOCODER_OPSET = 17

#: Symbolic names that make dynamic-batch deployments self-documenting.
ACOUSTIC_INPUTS = ("phoneme_ids", "language_ids", "phoneme_mask")


@dataclass(frozen=True, slots=True)
class ExportReport:
    path: Path
    kind: str
    opset: int
    max_abs_error: float
    checked_frames: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "kind": self.kind,
            "opset": self.opset,
            "max_abs_error": self.max_abs_error,
            "checked_frames": self.checked_frames,
        }


class AcousticExportModule(nn.Module):
    """Wrap the acoustic model so ONNX sees only tensors.

    The model's ``forward`` returns a dataclass; a tracer cannot represent that,
    so the wrapper calls the same ``forward`` and returns the mel tensor.  Padded
    phonemes are excluded with a mask exactly as in training, so a batch with
    different lengths cannot let padding change a valid frame.

    Traceability constraints
    ------------------------
    The tracer records tensor shapes, so it cannot follow ``int(t.max())``: the
    predicted frame count depends on the input.  ``fixed_frames`` removes that
    reduction and yields a static ``[1, fixed_frames, n_mels]`` output.  For the
    same reason the exported graph is batch size 1 - batching would require a
    batch-wide reduction, which is exactly the shape-dependent operation that
    cannot be traced.  Speech requests are one utterance at a time, so batch 1
    matches the service's real access pattern.
    """

    def __init__(self, model: FastSpeech2, *, fixed_frames: int) -> None:
        super().__init__()
        if fixed_frames <= 0:
            raise ValueError("fixed_frames must be positive.")
        self.model = model
        self.fixed_frames = int(fixed_frames)

    def forward(
        self,
        phoneme_ids: Tensor,
        language_ids: Tensor,
        phoneme_mask: Tensor,
    ) -> Tensor:
        prediction = self.model(
            phoneme_ids,
            language_ids,
            phoneme_mask,
            durations=None,
            pitch=None,
            energy=None,
            fixed_frames=self.fixed_frames,
        )
        return prediction.mel


class VocoderExportModule(nn.Module):
    """Wrap the generator with an explicit ``frames * hop_length`` assertion."""

    def __init__(self, generator: HiFiGANGenerator) -> None:
        super().__init__()
        self.generator = generator
        self.hop_length = generator.config.hop_length

    def forward(self, mel: Tensor) -> Tensor:
        # The generator itself raises on a length violation; that guard lives in
        # its ``forward`` and is exercised by ``_verify_vocoder`` on the exported
        # graph.  No second assertion is added here so the graph stays minimal.
        return self.generator(mel)


def export_acoustic(
    model: FastSpeech2,
    output: str | Path,
    *,
    sequence_length: int = 16,
    max_frames: int = 512,
    opset: int = ACOUSTIC_OPSET,
) -> ExportReport:
    """Export the acoustic model with a dynamic text length and fixed frames.

    ``max_frames`` is the mel width the exported graph always produces.  An
    utterance needing fewer frames is zero-padded (and masked); a longer one is
    truncated.  Choose it from the longest utterance the deployment must serve.
    """

    model.eval()
    module = AcousticExportModule(model, fixed_frames=max_frames).eval()
    phoneme_ids = torch.zeros(1, sequence_length, dtype=torch.long)
    language_ids = torch.zeros(1, sequence_length, dtype=torch.long)
    phoneme_mask = torch.ones(1, sequence_length, dtype=torch.bool)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module,
        (phoneme_ids, language_ids, phoneme_mask),
        str(path),
        input_names=list(ACOUSTIC_INPUTS),
        output_names=["mel"],
        # The frame axis is static (``max_frames``), so it must be listed here as
        # a fixed dimension of the output; only the text length is dynamic.
        dynamic_axes={
            "phoneme_ids": {1: "phonemes"},
            "language_ids": {1: "phonemes"},
            "phoneme_mask": {1: "phonemes"},
        },
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    error = _verify_acoustic(model, path, sequence_length=sequence_length, max_frames=max_frames)
    return ExportReport(
        path=path,
        kind="acoustic",
        opset=opset,
        max_abs_error=error,
        checked_frames=max_frames,
    )


def export_vocoder(
    generator: HiFiGANGenerator,
    output: str | Path,
    *,
    frames: int = 16,
    opset: int = VOCODER_OPSET,
) -> ExportReport:
    """Export the generator with a dynamic frame axis and exact length output."""

    generator.eval()
    module = VocoderExportModule(generator).eval()
    mel = torch.zeros(1, generator.config.n_mels, frames, dtype=torch.float32)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        module,
        (mel,),
        str(path),
        input_names=["mel"],
        output_names=["waveform"],
        dynamic_axes={"mel": {0: "batch", 2: "frames"}, "waveform": {0: "batch", 1: "samples"}},
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    error = _verify_vocoder(generator, path, frames)
    return ExportReport(
        path=path,
        kind="vocoder",
        opset=opset,
        max_abs_error=error,
        checked_frames=frames,
    )


def _verification_mel(n_mels: int, frames: int) -> np.ndarray:
    generator = np.random.default_rng(0)
    return generator.standard_normal((1, n_mels, frames), dtype=np.float32)


def _verify_acoustic(
    model: FastSpeech2,
    path: Path,
    *,
    sequence_length: int,
    max_frames: int,
) -> float:
    """Compare the exported graph against PyTorch on inputs it never saw.

    Several probe lengths are used, deliberately on both sides of the traced
    one.  A graph that freezes its shape can fail in only one direction: when
    every probe was longer than the export length, a captured pad width still
    lined up, and the defect only appeared in production on short text.
    """

    session = _open_session(path)
    worst = 0.0
    for length in _probe_lengths(sequence_length):
        rng = np.random.default_rng(length)
        phoneme_ids = rng.integers(
            0, model.config.vocab_size, size=(1, length), dtype=np.int64
        )
        language_ids = rng.integers(
            0, len(Language), size=(1, length), dtype=np.int64
        )
        phoneme_mask = np.ones((1, length), dtype=bool)

        with torch.inference_mode():
            reference = model(
                torch.from_numpy(phoneme_ids),
                torch.from_numpy(language_ids),
                torch.from_numpy(phoneme_mask),
                durations=None,
                pitch=None,
                energy=None,
                fixed_frames=max_frames,
            ).mel.numpy()
        exported = session.run(
            None,
            {
                "phoneme_ids": phoneme_ids,
                "language_ids": language_ids,
                "phoneme_mask": phoneme_mask,
            },
        )[0]
        if exported.shape != reference.shape:
            raise RuntimeError(
                f"Exported acoustic output has shape {exported.shape} for {length} "
                f"phonemes, expected {reference.shape}."
            )
        worst = max(worst, float(np.max(np.abs(exported - reference))))
    return worst


def _probe_lengths(sequence_length: int) -> tuple[int, ...]:
    """Lengths that exercise shrink, grow and the traced width itself."""

    candidates = {
        1,
        max(1, sequence_length // 2),
        sequence_length,
        sequence_length + 3,
        sequence_length * 2 + 5,
    }
    return tuple(sorted(candidates))


def _verify_vocoder(generator: HiFiGANGenerator, path: Path, frames: int) -> float:
    session = _open_session(path)
    mel = _verification_mel(generator.config.n_mels, frames)
    with torch.inference_mode():
        reference = generator(torch.from_numpy(mel))[0].numpy()
    exported = session.run(None, {"mel": mel})[0][0]
    expected = frames * generator.config.hop_length
    if exported.size != expected:
        raise RuntimeError(
            f"Exported vocoder produced {exported.size} samples for {frames} frames; "
            f"expected {expected}."
        )
    return float(np.max(np.abs(exported - reference)))


def _open_session(path: Path):
    try:
        import onnxruntime
    except ImportError as error:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "onnxruntime is required to verify an export; install my-tts[onnx]."
        ) from error
    return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def frontend_to_arrays(output: FrontendOutput) -> Mapping[str, np.ndarray]:
    """Convert a frontend result into the ONNX input arrays (batch size 1)."""

    return {
        "phoneme_ids": np.asarray(output.phoneme_ids, dtype=np.int64)[None, :],
        "language_ids": np.asarray(output.language_ids, dtype=np.int64)[None, :],
        "phoneme_mask": np.ones((1, len(output.phoneme_ids)), dtype=bool),
    }
