"""Thread-safe fakes used for async service tests (no real model claims)."""

from __future__ import annotations

import threading
from collections.abc import Callable

import numpy as np

from my_tts.interfaces import (
    AcousticModel,
    FrontendOutput,
    Language,
    StreamingVocoder,
    TextFrontend,
    TextSplitter,
)
from my_tts.pipeline import TTSPipeline
from my_tts.service.session import ServicePipelines


class EmptySplitter(TextSplitter):
    """Deliberately yields no units, to exercise the no-speakable-text path."""

    def feed(self, text: str) -> list[str]:
        return []

    def flush(self) -> list[str]:
        return []


class ServiceFrontend(TextFrontend):
    def __init__(self, *, empty: bool = False) -> None:
        self._lock = threading.Lock()
        self.processed: list[str] = []
        self._empty = empty

    def process(self, text: str) -> FrontendOutput:
        with self._lock:
            self.processed.append(text)
        length = max(1, len(text))
        return FrontendOutput(
            phoneme_ids=np.ones(length, dtype=np.int64),
            language_ids=np.zeros(length, dtype=np.int64),
            phonemes=("test",) * length,
            segments=(),
        )

    def splitter(self) -> TextSplitter:
        if self._empty:
            return EmptySplitter()
        return ServiceSplitter()


class ServiceSplitter(TextSplitter):
    """Splits on the reserved test delimiter ``|`` only."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, text: str) -> list[str]:
        self._buffer += text
        parts = self._buffer.split("|")
        self._buffer = parts.pop()
        return [part for part in parts if part]

    def flush(self) -> list[str]:
        remaining, self._buffer = self._buffer, ""
        return [remaining] if remaining else []


class ServiceAcoustic(AcousticModel):
    def __init__(self, gate: threading.Event | None = None) -> None:
        self.gate = gate
        self.calls = 0
        self._lock = threading.Lock()

    def infer(self, inputs: FrontendOutput) -> np.ndarray:
        with self._lock:
            self.calls += 1
        if self.gate is not None and not self.gate.is_set():
            self.gate.wait(timeout=5.0)
        return np.zeros((8, 4), dtype=np.float32)


class ServiceVocoder(StreamingVocoder):
    """Deterministic vocoder: ``hop_length`` samples per mel frame.

    ``hop_length`` must equal the real generator hop (256).  A fake with a hop
    of 1 makes ``frames * hop_length == frames``, which is exactly the
    coincidence that hid the generator's sample-count bug in the real model.
    """

    hop_length = 256

    def __init__(self) -> None:
        self.resets = 0
        self.calls = 0
        self._lock = threading.Lock()

    @property
    def sample_rate(self) -> int:
        return 22050

    def infer(self, mel_spectrogram: np.ndarray) -> np.ndarray:
        with self._lock:
            self.calls += 1
        return np.zeros(int(mel_spectrogram.shape[1]) * self.hop_length, dtype=np.float32)

    def stream(self, mel_chunks):
        for chunk in mel_chunks:
            yield np.zeros(int(chunk.shape[1]) * self.hop_length, dtype=np.float32)

    def reset(self) -> None:
        with self._lock:
            self.resets += 1


def service_pipelines(
    *,
    acoustic_workers: int = 1,
    vocoder_workers: int = 1,
    gate: threading.Event | None = None,
    max_pending_requests: int = 4,
    empty_splits: bool = False,
) -> tuple[ServicePipelines, list[TTSPipeline]]:
    created: list[TTSPipeline] = []

    def factory() -> TTSPipeline:
        pipeline = TTSPipeline(
            ServiceFrontend(empty=empty_splits),
            ServiceAcoustic(gate),
            ServiceVocoder(),
        )
        created.append(pipeline)
        return pipeline

    return (
        ServicePipelines(
            factory,
            acoustic_workers=acoustic_workers,
            vocoder_workers=vocoder_workers,
            max_pending_requests=max_pending_requests,
        ),
        created,
    )
