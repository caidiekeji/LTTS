"""Preprocessing cache and PyTorch dataset for bilingual FastSpeech2."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

from my_tts.data.alignment import load_duration_alignment
from my_tts.data.features import AcousticFeatureExtractor, FeatureSet, linear_mel
from my_tts.interfaces import TextFrontend

#: Arrays every cache directory must contain; ``metadata.json`` is the marker
#: written last, so its presence means all of these completed.
_CACHE_FILES = (
    "mel.npy",
    "duration.npy",
    "pitch.npy",
    "energy.npy",
    "voiced_mask.npy",
    "phoneme_ids.npy",
    "language_ids.npy",
)

#: Extra arrays the vocoder needs.  They are written by the same preprocessing
#: pass but are not part of the acoustic cache contract, so an older cache stays
#: valid for acoustic training: the dataset raises only when a vocoder sample is
#: requested without them.
_VOCODER_CACHE_FILES = (
    "waveform.npy",
    "mel_linear.npy",
    "waveform_frames.npy",
)

# Written by prepare_corpus as the record status; shared with the reader so the
# producer and consumer cannot drift apart again.
STATUS_TRAINABLE = "trainable"
STATUS_PENDING = "pending_alignment"


@dataclass(frozen=True, slots=True)
class TTSRecord:
    utterance_id: str
    audio_path: Path
    text: str
    alignment_path: Path
    speaker: str = ""

    def __post_init__(self) -> None:
        if not self.utterance_id or not self.text.strip():
            raise ValueError("utterance_id and non-empty text are required.")

    def to_dict(self) -> dict[str, str]:
        return {
            "utterance_id": self.utterance_id,
            "audio_path": str(self.audio_path),
            "text": self.text,
            "alignment_path": str(self.alignment_path),
            "speaker": self.speaker,
        }


@dataclass(frozen=True, slots=True)
class PreparedSample:
    record: TTSRecord
    cache_dir: Path

    def to_dict(self) -> dict[str, str]:
        return {**self.record.to_dict(), "cache_dir": str(self.cache_dir)}


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base_dir / path).resolve()


def _record_from_mapping(raw: Mapping[str, Any], base_dir: Path) -> TTSRecord:
    required = {"utterance_id", "audio_path", "text", "alignment_path"}
    allowed = required | {"speaker"}
    missing = required - set(raw)
    unknown = set(raw) - allowed
    if missing or unknown:
        raise ValueError(
            f"Invalid metadata record; missing={sorted(missing)}, "
            f"unknown={sorted(unknown)}"
        )
    return TTSRecord(
        utterance_id=str(raw["utterance_id"]),
        audio_path=_resolve_path(str(raw["audio_path"]), base_dir),
        text=str(raw["text"]),
        alignment_path=_resolve_path(str(raw["alignment_path"]), base_dir),
        speaker=str(raw.get("speaker", "")),
    )


# Reported by prepare_corpus for records without a forced alignment.  These are
# informational: they are not training records and must never be loaded as such.
_NON_TRAINING_FIELDS = {
    "status",
    "language",
    "cached",
    "frames",
    "phonemes",
    "elapsed_ms",
}


def read_manifest(path: str | Path) -> list[TTSRecord]:
    """Read raw JSONL metadata and resolve paths relative to the manifest.

    Diagnostic fields written by preprocessing (status, frame counts, timing)
    are accepted and ignored so one manifest format can serve both tools.
    """

    manifest = Path(path)
    records: list[TTSRecord] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError(f"Manifest line {line_number} must be a JSON object.")
            if raw.get("status") not in (None, STATUS_TRAINABLE):
                raise ValueError(
                    f"Manifest line {line_number} is not trainable "
                    f"(status={raw.get('status')!r})."
                )
            try:
                records.append(
                    _record_from_mapping(
                        {key: value for key, value in raw.items() if key not in _NON_TRAINING_FIELDS},
                        manifest.parent,
                    )
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid manifest line {line_number}: {error}") from error
    if not records:
        raise ValueError("Training metadata contains no samples.")
    return records


def read_prepared_manifest(path: str | Path) -> list[PreparedSample]:
    """Read prepared samples, refusing records that are not training-ready.

    ``prepare_corpus`` also lists mel-only caches for inspection.  Training on
    them would silently supervise against missing durations, so a non-trainable
    status is a hard error with a count of the offending records.
    """

    manifest = Path(path)
    samples: list[PreparedSample] = []
    skipped: list[str] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, dict) or "cache_dir" not in raw:
                raise ValueError(f"Prepared line {line_number} requires cache_dir.")
            status = raw.get("status")
            if status != STATUS_TRAINABLE:
                skipped.append(f"{raw.get('utterance_id', line_number)}:{status!r}")
                continue
            payload = {
                key: value
                for key, value in raw.items()
                if key not in _NON_TRAINING_FIELDS and key != "cache_dir"
            }
            cache_dir = _resolve_path(str(raw["cache_dir"]), manifest.parent)
            samples.append(
                PreparedSample(_record_from_mapping(payload, manifest.parent), cache_dir)
            )
    if skipped:
        preview = ", ".join(skipped[:5])
        raise ValueError(
            f"{len(skipped)} prepared record(s) are not trainable "
            f"(expected status={STATUS_TRAINABLE!r}): {preview}"
        )
    if not samples:
        raise ValueError("Prepared metadata contains no samples.")
    return samples


def write_prepared_manifest(samples: list[PreparedSample], path: str | Path) -> None:
    """Write trainable samples with the status field training validates.

    The status is emitted by the writer rather than only by the preprocessing
    script, so any producer of this format stays readable by the trainer.
    """

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for sample in samples:
            payload = {**sample.to_dict(), "status": STATUS_TRAINABLE}
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    temporary.replace(output)


class DataPreprocessor:
    """Create immutable, fingerprint-addressed per-utterance feature caches."""

    def __init__(
        self,
        frontend: TextFrontend,
        feature_extractor: AcousticFeatureExtractor,
        cache_root: str | Path,
    ) -> None:
        self.frontend = frontend
        self.feature_extractor = feature_extractor
        self.cache_root = Path(cache_root)

    def preprocess(self, record: TTSRecord) -> PreparedSample:
        fingerprint = self._fingerprint(record)
        cache_key = hashlib.sha256(
            f"{record.utterance_id}\0{fingerprint}".encode("utf-8")
        ).hexdigest()[:24]
        cache_dir = self.cache_root / cache_key
        prepared = PreparedSample(record=record, cache_dir=cache_dir)
        if self._cache_complete(cache_dir, fingerprint):
            return prepared

        frontend_output = self.frontend.process(record.text)
        features = self.feature_extractor.extract_file(record.audio_path)
        durations = load_duration_alignment(
            record.alignment_path,
            phoneme_count=len(frontend_output.phoneme_ids),
            mel_frames=features.frames,
        )

        cache_dir.mkdir(parents=True, exist_ok=True)
        arrays = {
            "mel.npy": features.mel,
            "duration.npy": durations,
            "pitch.npy": features.pitch,
            "energy.npy": features.energy,
            "voiced_mask.npy": features.voiced_mask,
            "phoneme_ids.npy": frontend_output.phoneme_ids,
            "language_ids.npy": frontend_output.language_ids,
            **self._vocoder_arrays(record.audio_path, features.frames),
        }
        for filename, array in arrays.items():
            np.save(cache_dir / filename, np.asarray(array), allow_pickle=False)

        # Metadata is written last and acts as the completion marker.  An
        # interrupted write is therefore rebuilt on the next preprocessing run.
        metadata = {
            **record.to_dict(),
            "fingerprint": fingerprint,
            "feature_config": asdict(self.feature_extractor.config),
        }
        with (cache_dir / "metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False, indent=2)
        return prepared

    def _vocoder_arrays(self, audio_path: Path, frames: int) -> dict[str, np.ndarray]:
        """Cache the raw waveform and the linear-mel target for the vocoder.

        The vocoder must be trained on the *same* mel the acoustic model
        produces.  That mel is computed from frames that were centred on the raw
        audio with ``center=True``, so the waveform is trimmed to the frames the
        generator will be asked to reconstruct: exactly ``frames * hop_length``
        samples starting two hops in (librosa's centred first frame).  Without
        this trim, the generator learns a constant offset between frame index and
        audio time, and every external utterance is shifted at inference.
        """
        audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
        config = self.feature_extractor.config
        mono = np.asarray(audio.mean(axis=1, dtype=np.float32), dtype=np.float32)
        if sample_rate != config.sample_rate:
            # Resample with the same helper the feature extractor uses so the
            # waveform here and the mel above describe identical audio.  Caching
            # the raw source rate would train the generator at the wrong speed.
            divisor = math.gcd(sample_rate, config.sample_rate)
            mono = resample_poly(
                mono,
                config.sample_rate // divisor,
                sample_rate // divisor,
            ).astype(np.float32)
        if mono.shape[0] < frames * config.hop_length:
            # Match librosa's ``center=True`` frame grid: frame ``t`` is centred
            # at ``t * hop_length`` after the signal is padded by ``n_fft // 2``,
            # so the audio belonging to frames ``[0, frames)`` starts one hop in.
            # A short file is zero-padded instead of rejected: librosa already
            # analysed its reflected padding, and the generator must be taught to
            # reconstruct that same (absent) audio rather than be skipped.
            length = frames * config.hop_length
            window = mono[config.hop_length :]
            window = np.pad(window, (0, max(0, length - window.shape[0])), mode="constant")
        else:
            start = config.hop_length
            length = frames * config.hop_length
            window = mono[start : start + length]
        linear = linear_mel(mono, config)
        linear = linear[:frames]
        return {
            "waveform.npy": window.astype(np.float32, copy=False),
            "mel_linear.npy": linear.astype(np.float32, copy=False),
            "waveform_frames.npy": np.asarray([frames], dtype=np.int64),
        }

    def _fingerprint(self, record: TTSRecord) -> str:
        audio_stat = record.audio_path.stat()
        alignment_stat = record.alignment_path.stat()
        vocabulary = getattr(self.frontend, "vocabulary", None)
        vocabulary_payload = (
            dict(sorted(vocabulary.phoneme2id.items())) if vocabulary is not None else None
        )
        payload = {
            "audio_path": str(record.audio_path.resolve()),
            "audio_size": audio_stat.st_size,
            "audio_mtime_ns": audio_stat.st_mtime_ns,
            "alignment_path": str(record.alignment_path.resolve()),
            "alignment_size": alignment_stat.st_size,
            "alignment_mtime_ns": alignment_stat.st_mtime_ns,
            "text": record.text,
            "features": asdict(self.feature_extractor.config),
            "vocabulary": vocabulary_payload,
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _cache_complete(cache_dir: Path, fingerprint: str) -> bool:
        if not all((cache_dir / filename).is_file() for filename in _CACHE_FILES):
            return False
        metadata_path = cache_dir / "metadata.json"
        if not metadata_path.is_file():
            return False
        try:
            with metadata_path.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            return metadata.get("fingerprint") == fingerprint
        except (OSError, json.JSONDecodeError):
            return False


class TTSDataset(Dataset):
    """Load validated prepared samples; no feature extraction occurs here.

    ``with_vocoder=True`` additionally returns the raw waveform and linear-mel
    target used to train the HiFi-GAN generator.  The acoustic default stays
    unchanged, so existing caches keep working for FastSpeech2 training.
    """

    def __init__(self, samples: list[PreparedSample], *, with_vocoder: bool = False) -> None:
        if not samples:
            raise ValueError("TTSDataset requires at least one prepared sample.")
        self.samples = samples
        self.with_vocoder = with_vocoder
        if with_vocoder:
            missing = [
                str(sample.cache_dir)
                for sample in samples
                if not all((sample.cache_dir / name).is_file() for name in _VOCODER_CACHE_FILES)
            ]
            if missing:
                raise ValueError(
                    f"{len(missing)} cache(s) lack vocoder arrays "
                    f"({', '.join(_VOCODER_CACHE_FILES)}); re-run preprocessing. "
                    f"First: {missing[0]}"
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        cache = sample.cache_dir
        arrays = {
            filename.removesuffix(".npy"): np.load(cache / filename, allow_pickle=False)
            for filename in _CACHE_FILES
        }
        features = FeatureSet(
            mel=arrays["mel"],
            pitch=arrays["pitch"],
            energy=arrays["energy"],
            voiced_mask=arrays["voiced_mask"],
            sample_rate=self._read_sample_rate(cache),
        )
        phoneme_ids = np.asarray(arrays["phoneme_ids"], dtype=np.int64)
        language_ids = np.asarray(arrays["language_ids"], dtype=np.int64)
        durations = np.asarray(arrays["duration"], dtype=np.int64)
        if phoneme_ids.ndim != 1 or language_ids.shape != phoneme_ids.shape:
            raise ValueError("Cached phoneme/language sequences are invalid.")
        if durations.shape != phoneme_ids.shape or int(durations.sum()) != features.frames:
            raise ValueError("Cached durations no longer align with phonemes and mel frames.")

        item = {
            "utterance_id": sample.record.utterance_id,
            "speaker": sample.record.speaker,
            "text": sample.record.text,
            "phoneme_ids": torch.from_numpy(phoneme_ids),
            "language_ids": torch.from_numpy(language_ids),
            "mel": torch.from_numpy(features.mel),
            "duration": torch.from_numpy(durations),
            "pitch": torch.from_numpy(features.pitch),
            "energy": torch.from_numpy(features.energy),
            "voiced_mask": torch.from_numpy(features.voiced_mask),
        }
        if self.with_vocoder:
            waveform = np.load(cache / "waveform.npy", allow_pickle=False)
            linear = np.load(cache / "mel_linear.npy", allow_pickle=False)
            frames = int(linear.shape[0])
            if waveform.ndim != 1 or waveform.shape[0] != frames * self._hop_length(cache):
                # The generator reconstructs exactly ``frames * hop`` samples; a
                # shorter waveform would train it against zero-padded silence.
                raise ValueError(
                    f"Cached waveform for {sample.record.utterance_id} has "
                    f"{waveform.shape[0]} samples but {frames} frames imply "
                    f"{frames * self._hop_length(cache)}; re-run preprocessing."
                )
            item["waveform"] = torch.from_numpy(np.asarray(waveform, dtype=np.float32))
            item["mel_linear"] = torch.from_numpy(np.asarray(linear, dtype=np.float32).T)
        return item

    @staticmethod
    def _read_sample_rate(cache: Path) -> int:
        return int(TTSDataset._read_feature_config(cache)["sample_rate"])

    @staticmethod
    def _hop_length(cache: Path) -> int:
        return int(TTSDataset._read_feature_config(cache)["hop_length"])

    @staticmethod
    def _read_feature_config(cache: Path) -> Mapping[str, Any]:
        with (cache / "metadata.json").open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        config = metadata.get("feature_config")
        if not isinstance(config, dict):
            raise ValueError(f"{cache} has no feature_config metadata.")
        return config
