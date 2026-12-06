"""Unit tests for orchestration contracts, using explicit deterministic doubles."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
import pytest

from my_tts import (
    AcousticModel,
    FrontendOutput,
    Language,
    StreamingVocoder,
    TextFrontend,
    TextSplitter,
    TTSPipeline,
)
from my_tts.utils.audio import float_to_pcm16


class FakeFrontend(TextFrontend):
    """Test-only frontend; no claim of real G2P behavior is made."""

    def __init__(self) -> None:
        self.inputs: list[str] = []

    def process(self, text: str) -> FrontendOutput:
        self.inputs.append(text)
        length = len(text)
        return FrontendOutput(
            phoneme_ids=np.ones(length, dtype=np.int64),
            language_ids=np.zeros(length, dtype=np.int64),
            phonemes=("test",) * length,
            segments=(),
        )

    def splitter(self) -> TextSplitter:
        return FakeSplitter()


class FakeSplitter(TextSplitter):
    """Splits on a reserved test delimiter instead of natural-language rules."""

    def feed(self, text: str) -> list[str]:
        return [part for part in text.split("|") if part]

    def flush(self) -> list[str]:
        return []


class FakeAcousticModel(AcousticModel):
    def __init__(self) -> None:
        self.inputs: list[FrontendOutput] = []

    def infer(self, inputs: FrontendOutput) -> np.ndarray:
        self.inputs.append(inputs)
        return np.zeros((80, 4), dtype=np.float32)


class FakeVocoder(StreamingVocoder):
    """Records which vocoder entry point the pipeline used.

    The pipeline hands each completed synthesis unit to ``infer`` as one
    contiguous spectrogram and returns exactly ``frames * hop_length`` samples,
    so the test double derives its length from the mel it receives.
    """

    hop_length = 8

    def __init__(self) -> None:
        self.reset_count = 0
        self.offline_calls = 0
        self.stream_calls = 0
        self.stream_lengths: list[int] = []
        self.phase = "offline"

    @property
    def sample_rate(self) -> int:
        return 22050

    def infer(self, mel_spectrogram: np.ndarray) -> np.ndarray:
        samples = int(mel_spectrogram.shape[1]) * self.hop_length
        if self.phase == "offline":
            self.offline_calls += 1
        else:
            self.stream_calls += 1
        return np.zeros(samples, dtype=np.float32)

    def stream(self, mel_chunks: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        for chunk in mel_chunks:
            self.stream_lengths.append(int(chunk.shape[1]))
            yield np.zeros(int(chunk.shape[1]) * self.hop_length, dtype=np.float32)

    def reset(self) -> None:
        self.reset_count += 1


def make_pipeline() -> tuple[
    TTSPipeline,
    FakeFrontend,
    FakeAcousticModel,
    FakeVocoder,
]:
    frontend = FakeFrontend()
    acoustic = FakeAcousticModel()
    vocoder = FakeVocoder()
    pipeline = TTSPipeline(frontend, acoustic, vocoder)
    return pipeline, frontend, acoustic, vocoder


def test_offline_and_streaming_share_model_instances() -> None:
    pipeline, _, acoustic, vocoder = make_pipeline()

    offline = pipeline.synthesize("ab")
    vocoder.phase = "stream"
    chunks = list(pipeline.stream_synthesize("a|b"))

    assert pipeline.acoustic_model is acoustic
    assert pipeline.vocoder is vocoder
    assert offline.waveform.dtype == np.float32
    assert offline.sample_rate == 22050
    assert vocoder.offline_calls == 1
    # Two units -> two vocoder calls, plus the empty terminal chunk (no call).
    assert vocoder.stream_calls == 2
    assert len(acoustic.inputs) == 3
    # Both entry points reset before and after inference.
    assert vocoder.reset_count == 4


def test_stream_has_ordered_audio_and_empty_terminal_chunk() -> None:
    pipeline, frontend, _, _ = make_pipeline()

    chunks = list(pipeline.stream_synthesize("left|right"))

    assert frontend.inputs == ["left", "right"]
    assert [chunk.seq for chunk in chunks] == [0, 1, 2]
    assert [chunk.is_final for chunk in chunks] == [False, False, True]
    # Two units, each 4 mel frames, and the fake vocoder emits hop_length samples
    # per frame -> 64 PCM16 bytes per unit; the terminal chunk carries no audio.
    assert [len(chunk.pcm) for chunk in chunks] == [64, 64, 0]
    assert "first_audio_ms" in chunks[0].timings
    assert "request_wall_ms" in chunks[-1].timings


def test_worker_context_conserves_mel_and_pcm_length() -> None:
    pipeline, _, _, vocoder = make_pipeline()
    context = pipeline.worker_context()

    mel = context.encode_unit("ab")
    samples, pcm = context.mel_to_pcm(mel)

    assert vocoder.offline_calls == 1
    assert samples == mel.shape[1] * vocoder.hop_length
    assert len(pcm) == samples * 2
    assert np.frombuffer(pcm, dtype="<i2").tolist() == [0] * samples


def test_worker_context_slices_mel_with_configured_overlap() -> None:
    pipeline = TTSPipeline(
        FakeFrontend(),
        FakeAcousticModel(),
        FakeVocoder(),
        chunk_frames=3,
        overlap_frames=1,
    )
    context = pipeline.worker_context()

    chunks = list(context.iter_mel_chunks(np.zeros((80, 7), dtype=np.float32)))

    # Seven unique frames split with step 2: 2, then 3 (1 shared + 2 new), then 3,
    # then 2. Nothing beyond the real overlap is duplicated and no frame skipped.
    assert [chunk.shape[1] for chunk in chunks] == [2, 3, 3, 2]
    assert sum(chunk.shape[1] for chunk in chunks) - (len(chunks) - 1) == 7


def test_pipeline_rejects_overlap_not_shorter_than_chunk() -> None:
    with pytest.raises(ValueError, match="overlap_frames"):
        TTSPipeline(FakeFrontend(), FakeAcousticModel(), FakeVocoder(), chunk_frames=4, overlap_frames=4)


def test_iter_units_is_incremental_and_bounded() -> None:
    pipeline, _, _, _ = make_pipeline()

    units = list(pipeline.iter_units("a|b|"))

    assert units == [(0, "a"), (1, "b")]


def test_empty_stream_returns_only_terminal_chunk() -> None:
    pipeline, frontend, acoustic, vocoder = make_pipeline()

    chunks = list(pipeline.stream_synthesize("  "))

    assert len(chunks) == 1
    assert chunks[0].is_final
    assert chunks[0].pcm == b""
    assert frontend.inputs == []
    assert acoustic.inputs == []
    assert vocoder.reset_count == 2


def test_closing_stream_early_resets_vocoder() -> None:
    pipeline, _, _, vocoder = make_pipeline()
    stream = pipeline.stream_synthesize("a|b")

    first = next(stream)
    assert first.seq == 0
    stream.close()
    assert vocoder.reset_count == 2


def test_frontend_output_rejects_misaligned_sequences() -> None:
    with pytest.raises(ValueError, match="must align"):
        FrontendOutput(
            phoneme_ids=np.array([1, 2], dtype=np.int64),
            language_ids=np.array([Language.ZH], dtype=np.int64),
            phonemes=("a", "b"),
            segments=(),
        )


def test_pcm16_conversion_clips_without_integer_wraparound() -> None:
    waveform = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)

    decoded = np.frombuffer(float_to_pcm16(waveform), dtype="<i2")

    assert decoded.tolist() == [-32768, -32768, 0, 32767, 32767]
