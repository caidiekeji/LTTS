"""Core contracts shared by offline synthesis and streaming synthesis.

The interfaces deliberately operate on NumPy arrays at module boundaries.  This
keeps tensor-device handling inside model implementations and prevents the
pipeline from depending on a particular PyTorch module layout.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

IntArray: TypeAlias = NDArray[np.int64]
FloatArray: TypeAlias = NDArray[np.float32]
Timings: TypeAlias = Mapping[str, float]


class Language(IntEnum):
    """Language embedding IDs required by the bilingual acoustic model."""

    ZH = 0
    EN = 1
    BOUNDARY = 2


@dataclass(frozen=True, slots=True)
class LanguageSegment:
    """A normalized text span and its detected language."""

    text: str
    language: Language

    def __post_init__(self) -> None:
        if not self.text:
            raise ValueError("A language segment must contain text.")


@dataclass(frozen=True, slots=True)
class FrontendOutput:
    """Immutable, aligned frontend tensors for one synthesis unit.

    ``phoneme_ids``, ``language_ids`` and ``phonemes`` must have identical
    lengths.  A language-switch marker occupies a real position in all three
    sequences, so the acoustic model never has to infer boundary alignment.
    """

    phoneme_ids: IntArray
    language_ids: IntArray
    phonemes: tuple[str, ...]
    segments: tuple[LanguageSegment, ...]

    def __post_init__(self) -> None:
        phoneme_ids = np.asarray(self.phoneme_ids, dtype=np.int64)
        language_ids = np.asarray(self.language_ids, dtype=np.int64)
        if phoneme_ids.ndim != 1 or language_ids.ndim != 1:
            raise ValueError("Phoneme and language IDs must be one-dimensional.")
        if not (len(phoneme_ids) == len(language_ids) == len(self.phonemes)):
            raise ValueError("Phoneme, language and symbol sequences must align.")
        if len(phoneme_ids) == 0:
            raise ValueError("Frontend output cannot be empty.")
        if np.any(phoneme_ids < 0):
            raise ValueError("Phoneme IDs must be non-negative.")
        valid_languages = {int(language) for language in Language}
        if any(int(value) not in valid_languages for value in language_ids):
            raise ValueError("Language IDs contain an unsupported value.")

        # Read-only arrays prevent accidental in-place changes by model code.
        phoneme_ids.setflags(write=False)
        language_ids.setflags(write=False)
        object.__setattr__(self, "phoneme_ids", phoneme_ids)
        object.__setattr__(self, "language_ids", language_ids)


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    """Complete offline synthesis output in normalized float PCM format."""

    waveform: FloatArray
    sample_rate: int
    timings: Timings

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("Sample rate must be positive.")


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """One ordered streaming result; ``pcm`` is signed little-endian PCM16."""

    seq: int
    is_final: bool
    pcm: bytes
    sample_rate: int
    timings: Timings

    def __post_init__(self) -> None:
        if self.seq < 0:
            raise ValueError("Chunk sequence number must be non-negative.")
        if self.sample_rate <= 0:
            raise ValueError("Sample rate must be positive.")
        if len(self.pcm) % 2:
            raise ValueError("PCM16 payload must contain an even byte count.")


class TextFrontend(ABC):
    """Converts normalized bilingual text into aligned model inputs."""

    @abstractmethod
    def process(self, text: str) -> FrontendOutput:
        """Normalize, segment and phonemize one complete text unit."""

    @abstractmethod
    def splitter(self) -> TextSplitter:
        """Create a fresh request-local splitter with the same vocabulary."""


class TextSplitter(ABC):
    """Incremental text splitter; each request must own a separate instance."""

    @abstractmethod
    def feed(self, text: str) -> list[str]:
        """Append text and return every newly completed synthesis unit."""

    @abstractmethod
    def flush(self) -> list[str]:
        """Return buffered text at end-of-input and clear internal state."""


class AcousticModel(ABC):
    """FastSpeech2-compatible acoustic inference contract."""

    @abstractmethod
    def infer(self, inputs: FrontendOutput) -> FloatArray:
        """Return a float32 mel spectrogram with shape ``[n_mels, frames]``."""


class StreamingVocoder(ABC):
    """HiFi-GAN-compatible offline and chunked inference contract.

    Implementations must use the same trained weights in ``infer`` and
    ``stream``.  Mutable overlap buffers belong to a single active request and
    must be cleared by ``reset`` between requests.
    """

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        """Output PCM sample rate in Hz."""

    @abstractmethod
    def infer(self, mel_spectrogram: FloatArray) -> FloatArray:
        """Vocode a complete ``[n_mels, frames]`` mel spectrogram."""

    @abstractmethod
    def stream(self, mel_chunks: Iterable[FloatArray]) -> Iterator[FloatArray]:
        """Vocode ordered mel chunks and yield normalized float32 waveform."""

    @abstractmethod
    def reset(self) -> None:
        """Clear overlap/history buffers before or after a synthesis request."""
