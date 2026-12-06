"""Shared-weight offline and streaming text-to-speech pipeline."""

from __future__ import annotations

import threading
from collections.abc import Iterator

import numpy as np

from my_tts.interfaces import (
    AcousticModel,
    AudioChunk,
    FloatArray,
    SynthesisResult,
    StreamingVocoder,
    TextFrontend,
    TextSplitter,
)
from my_tts.models.streaming_vocoder import blend_overlap
from my_tts.utils.audio import float_to_pcm16, validate_mel, validate_waveform
from my_tts.utils.timing import LatencyTracker


class WorkerContext:
    """Per-worker passive encoding core paired with that worker's vocoder."""

    def __init__(
        self,
        frontend: TextFrontend,
        acoustic_model: AcousticModel,
        vocoder: StreamingVocoder,
        *,
        chunk_frames: int = 20,
        overlap_frames: int = 0,
    ) -> None:
        if chunk_frames <= 0:
            raise ValueError("chunk_frames must be positive.")
        if not 0 <= overlap_frames < chunk_frames:
            raise ValueError("overlap_frames must be in [0, chunk_frames).")
        self._frontend = frontend
        self._acoustic_model = acoustic_model
        self._vocoder = vocoder
        self._chunk_frames = chunk_frames
        self._overlap_frames = overlap_frames

    @property
    def sample_rate(self) -> int:
        return self._vocoder.sample_rate

    @property
    def vocoder(self) -> StreamingVocoder:
        return self._vocoder

    def encode_unit(self, text: str) -> FloatArray:
        """Frontend + acoustic inference for one unit; no request-level state."""

        frontend_output = self._frontend.process(text)
        return validate_mel(self._acoustic_model.infer(frontend_output))

    def iter_mel_chunks(self, mel: FloatArray) -> Iterator[FloatArray]:
        """Slice one unit's mel into ``chunk_frames`` blocks sharing an overlap.

        The first block starts at frame 0.  Each following block replays the
        last ``overlap_frames`` frames of its predecessor and then adds only new
        frames, so the shared frames describe identical audio and the final block
        is never padded with repeated content.  Removing the duplicated region
        is the consumer's job (see ``StreamingHiFiGANVocoder`` / ``blend_overlap``).
        """

        frames = int(mel.shape[1])
        if frames <= 0:
            return
        step = self._chunk_frames - self._overlap_frames
        start = 0
        is_first = True
        while start < frames:
            new_frames = min(step, frames - start)
            begin = start if is_first else start - self._overlap_frames
            yield mel[:, begin : start + new_frames]
            start += new_frames
            is_first = False

    def mel_to_pcm(self, mel: FloatArray) -> tuple[int, bytes]:
        """Vocode one completed unit; returns ``(sample_count, pcm16_bytes)``.

        A single unit is vocoded as one contiguous spectrogram: the generator is
        convolutional, so splitting it into blocks without overlap would create
        seam artifacts for no latency benefit (the unit's mel already exists).
        Sample count therefore equals ``frames * hop_length`` exactly.
        """

        waveform = self.vocode_chunk(mel)
        expected = int(mel.shape[1]) * self.hop_length
        if waveform.size != expected:
            raise RuntimeError(
                f"Vocoder returned {waveform.size} samples for {mel.shape[1]} "
                f"frames; expected {expected}."
            )
        return int(waveform.size), float_to_pcm16(waveform)

    def vocode_chunk(self, mel: FloatArray) -> FloatArray:
        """Vocode one mel block; output is ``frames * hop_length`` samples.

        Block length is *not* validated against the whole unit: callers that
        stream a unit in overlapping blocks need per-block output to compute
        the overlap.  ``mel_to_pcm`` keeps the whole-unit check.
        """

        return validate_waveform(self._vocoder.infer(mel))

    def iter_pcm_chunks(self, mel: FloatArray) -> Iterator[FloatArray]:
        """Vocode one unit in overlapping blocks, yielding PCM-ready blocks.

        Each block after the first shares ``overlap_frames`` mel frames with its
        predecessor, so ``blend_overlap`` removes the duplicated region exactly
        once.  Concatenating every yielded block reproduces ``frames *
        hop_length`` samples for the whole unit.
        """

        frames = int(mel.shape[1])
        hop = self.hop_length
        overlap_samples = self._overlap_frames * hop
        if frames <= self._chunk_frames or hop <= 1:
            yield self.vocode_chunk(mel)
            return

        buffered: FloatArray | None = None
        for chunk in self.iter_mel_chunks(mel):
            waveform = self.vocode_chunk(chunk)
            if buffered is None:
                buffered = waveform
                continue
            buffered = blend_overlap(buffered, waveform, overlap_samples)
            if overlap_samples:
                # Hold back the shared tail until the next block can blend it.
                yield buffered[:-overlap_samples]
                buffered = buffered[-overlap_samples:]
            else:
                yield buffered
                buffered = np.zeros(0, dtype=np.float32)
        if buffered is not None and buffered.size:
            yield buffered

    @property
    def hop_length(self) -> int:
        return int(getattr(self._vocoder, "hop_length", 1))

    def reset(self) -> None:
        self._vocoder.reset()


class TTSPipeline:
    """Coordinate frontend, acoustic model and vocoder for one model worker.

    Both public synthesis paths use the exact same model objects.  A lock
    serializes inference on a pipeline instance because a streaming vocoder has
    request-local overlap buffers.  The service layer therefore assigns one
    pipeline per worker thread and never shares a pipeline between requests.

    Passive three-stage core
    ------------------------
    ``_encode_unit`` performs frontend + FastSpeech2 for one text unit and
    ``_mel_to_pcm`` vocodes one mel chunk.  They touch no pipeline-level
    mutable state, so a service worker can interleave acoustic and vocoder work
    across pipeline instances.  The generator API below wraps them with the
    request-level lock and reset semantics used by offline and library callers.
    """

    def __init__(
        self,
        frontend: TextFrontend,
        acoustic_model: AcousticModel,
        vocoder: StreamingVocoder,
        *,
        chunk_frames: int = 20,
        overlap_frames: int = 0,
    ) -> None:
        self._frontend = frontend
        self._acoustic_model = acoustic_model
        self._vocoder = vocoder
        self._inference_lock = threading.Lock()
        # Validated once here so a bad configuration fails at construction.
        self._chunk_frames = chunk_frames
        self._overlap_frames = overlap_frames
        self.worker_context()

    @property
    def acoustic_model(self) -> AcousticModel:
        """Expose the shared instance for checkpoint loading and diagnostics."""

        return self._acoustic_model

    @property
    def vocoder(self) -> StreamingVocoder:
        """Expose the shared instance for checkpoint loading and diagnostics."""

        return self._vocoder

    @property
    def frontend(self) -> TextFrontend:
        return self._frontend

    @property
    def sample_rate(self) -> int:
        return self._vocoder.sample_rate

    def new_splitter(self) -> TextSplitter:
        """Create request-local splitting state; splitters are never shared."""

        return self._frontend.splitter()

    def worker_context(self) -> WorkerContext:
        """Return a passive encoding context sharing this pipeline's models."""

        return WorkerContext(
            self._frontend,
            self._acoustic_model,
            self._vocoder,
            chunk_frames=self._chunk_frames,
            overlap_frames=self._overlap_frames,
        )

    @property
    def chunk_frames(self) -> int:
        """Mel frames per streaming vocoder block, as configured."""
        return self._chunk_frames

    @property
    def overlap_frames(self) -> int:
        return self._overlap_frames

    # --------------------------------------------------------------- offline
    def synthesize(self, text: str) -> SynthesisResult:
        """Synthesize one complete non-empty input without streaming chunking."""

        if not text.strip():
            raise ValueError("Offline synthesis requires non-empty text.")
        tracker = LatencyTracker()
        with self._inference_lock:
            self.reset()
            try:
                with tracker.measure("frontend.total_ms"):
                    frontend_output = self._frontend.process(text)
                with tracker.measure("acoustic.total_ms"):
                    mel = validate_mel(self._acoustic_model.infer(frontend_output))
                with tracker.measure("vocoder.total_ms"):
                    waveform = validate_waveform(self._vocoder.infer(mel))
                tracker.mark_once("request_wall_ms")
                return SynthesisResult(
                    waveform=waveform,
                    sample_rate=self.sample_rate,
                    timings=tracker.snapshot(),
                )
            finally:
                # Reset on both success and failure so one utterance cannot
                # contaminate the first chunk of the next utterance.
                self.reset()

    def reset(self) -> None:
        """Clear request-level state of the vocoder (and any future buffers)."""

        self._vocoder.reset()

    # -------------------------------------------------------------- streaming
    def iter_units(self, text: str) -> Iterator[tuple[int, str]]:
        """Incrementally split ``text``, yielding ``(index, unit)``."""

        splitter = self.new_splitter()
        index = 0
        for unit in splitter.feed(text):
            if unit.strip():
                yield index, unit
                index += 1
        for unit in splitter.flush():
            if unit.strip():
                yield index, unit
                index += 1

    def stream_synthesize(self, text: str) -> Iterator[AudioChunk]:
        """Yield PCM16 chunks followed by one empty terminal chunk.

        Audio chunks have ``is_final=False`` and monotonically increasing
        sequence numbers.  The terminal chunk carries no PCM and has
        ``is_final=True``, so the last audio never waits for an end marker.
        Closing early still resets vocoder state, as cancellation requires.
        """

        tracker = LatencyTracker()
        with self._inference_lock:
            self.reset()
            try:
                seq = 0
                for index, unit in self.iter_units(text):
                    with tracker.measure("frontend.total_ms"):
                        frontend_output = self._frontend.process(unit)
                    with tracker.measure("acoustic.total_ms"):
                        mel = validate_mel(self._acoustic_model.infer(frontend_output))
                    with tracker.measure("vocoder.total_ms"):
                        pieces = self._vocode_streaming(mel)
                    for piece in pieces:
                        tracker.mark_once("first_audio_ms")
                        yield AudioChunk(
                            seq=seq,
                            is_final=False,
                            pcm=float_to_pcm16(piece),
                            sample_rate=self.sample_rate,
                            timings=tracker.snapshot(),
                        )
                        seq += 1

                # Measured wall time, not a hardware-independent latency claim.
                tracker.mark_once("request_wall_ms")
                yield AudioChunk(
                    seq=seq,
                    is_final=True,
                    pcm=b"",
                    sample_rate=self.sample_rate,
                    timings=tracker.snapshot(),
                )
            finally:
                self.reset()

    def _vocode_streaming(self, mel: FloatArray) -> list[FloatArray]:
        """Vocode one unit in overlapping blocks and cross-fade their seams.

        The blocks share real mel frames, so each shared region is produced twice
        and is blended once instead of being concatenated twice.  Total emitted
        samples equal ``frames * hop_length`` exactly.
        """

        hop = int(getattr(self._vocoder, "hop_length", 1))
        if hop <= 1 or self._chunk_frames <= 0 or mel.shape[1] <= self._chunk_frames:
            return [validate_waveform(self._vocoder.infer(mel))]

        chunks = list(self.worker_context().iter_mel_chunks(mel))
        overlap_samples = self._overlap_frames * hop
        fused = validate_waveform(self._vocoder.infer(chunks[0]))
        for chunk in chunks[1:]:
            current = validate_waveform(self._vocoder.infer(chunk))
            fused = blend_overlap(fused, current, overlap_samples)
        return [fused]
