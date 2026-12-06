"""Strict YAML configuration loading for runtime components."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True, slots=True)
class AudioConfig:
    sample_rate: int = 22050
    n_mels: int = 80
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    fmin: float = 0.0
    fmax: float = 8000.0
    f0_min: float = 65.0
    f0_max: float = 800.0
    log_floor: float = 1e-5

    def __post_init__(self) -> None:
        positive = (self.sample_rate, self.n_mels, self.n_fft, self.win_length, self.hop_length)
        if any(value <= 0 for value in positive):
            raise ValueError("Audio dimensions and sample rate must be positive.")


@dataclass(frozen=True, slots=True)
class StreamingConfig:
    chunk_frames: int = 20
    overlap_frames: int = 4
    queue_maxsize: int = 4
    prebuffer_chunks: int = 2
    session_timeout_seconds: float = 60.0

    def __post_init__(self) -> None:
        if self.chunk_frames <= 0:
            raise ValueError("chunk_frames must be positive.")
        if not 0 <= self.overlap_frames < self.chunk_frames:
            raise ValueError("overlap_frames must be in [0, chunk_frames).")
        if self.queue_maxsize <= 0 or self.prebuffer_chunks < 0:
            raise ValueError("Queue size must be positive and prebuffer non-negative.")
        if self.session_timeout_seconds <= 0:
            raise ValueError("Session timeout must be positive.")


@dataclass(frozen=True, slots=True)
class AppConfig:
    audio: AudioConfig = AudioConfig()
    streaming: StreamingConfig = StreamingConfig()


@dataclass(frozen=True, slots=True)
class ModelSections:
    """Validated model hyperparameter mappings parsed from model YAML."""

    acoustic: Mapping[str, Any]
    vocoder: Mapping[str, Any]
    training: Mapping[str, Any]
    loss: Mapping[str, Any]
    #: HiFi-GAN optimiser/training settings.  Defaults are provided so existing
    #: configurations without the section keep loading unchanged.
    vocoder_training: Mapping[str, Any] = field(default_factory=dict)


def load_model_sections(path: str | Path) -> ModelSections:
    """Parse model YAML and require the acoustic, vocoder and training sections.

    Hyperparameters are passed to their dataclasses for validation rather than
    duplicated here, so a missing or extra field fails at construction instead
    of being silently ignored.
    """

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("The model configuration root must be a mapping.")
    _strict_keys(
        raw,
        {"acoustic", "vocoder", "training", "loss", "paths", "vocoder_training"},
        "model",
    )
    sections: dict[str, Mapping[str, Any]] = {}
    for name in ("acoustic", "vocoder", "training"):
        value = raw.get(name)
        if not isinstance(value, dict):
            raise ValueError(f"Model section '{name}' must be a mapping.")
        sections[name] = value
    loss = raw.get("loss", {})
    if not isinstance(loss, dict):
        raise ValueError("Model loss section must be a mapping.")
    paths = raw.get("paths", {})
    if not isinstance(paths, dict):
        raise ValueError("Model paths must be a mapping.")
    _strict_keys(paths, {"vocab", "checkpoint_root"}, "paths")
    vocoder_training = raw.get("vocoder_training", {})
    if not isinstance(vocoder_training, dict):
        raise ValueError("Model vocoder_training section must be a mapping.")
    return ModelSections(
        **sections,
        loss=loss,
        vocoder_training=vocoder_training,
    )


def load_raw_model_config(path: str | Path) -> dict[str, Mapping[str, Any]]:
    """Return the validated sections, including optional ``paths`` and ``loss``."""

    sections = load_model_sections(path)
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return {
        "acoustic": sections.acoustic,
        "vocoder": sections.vocoder,
        "training": sections.training,
        "loss": sections.loss,
        "vocoder_training": sections.vocoder_training,
        "paths": raw.get("paths", {}),
    }


def _strict_keys(raw: Mapping[str, Any], allowed: set[str], section: str) -> None:
    unknown = set(raw) - allowed
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown keys in {section}: {names}")


def load_config(path: str | Path) -> AppConfig:
    """Load known YAML fields and fail fast on misspelled configuration keys."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("The configuration root must be a mapping.")
    _strict_keys(raw, {"audio", "streaming"}, "root")

    audio_raw = raw.get("audio", {})
    streaming_raw = raw.get("streaming", {})
    if not isinstance(audio_raw, dict) or not isinstance(streaming_raw, dict):
        raise ValueError("audio and streaming sections must be mappings.")
    _strict_keys(
        audio_raw,
        {
            "sample_rate",
            "n_mels",
            "n_fft",
            "win_length",
            "hop_length",
            "fmin",
            "fmax",
            "f0_min",
            "f0_max",
            "log_floor",
        },
        "audio",
    )
    _strict_keys(
        streaming_raw,
        {
            "chunk_frames",
            "overlap_frames",
            "queue_maxsize",
            "prebuffer_chunks",
            "session_timeout_seconds",
        },
        "streaming",
    )
    return AppConfig(
        audio=AudioConfig(**audio_raw),
        streaming=StreamingConfig(**streaming_raw),
    )
