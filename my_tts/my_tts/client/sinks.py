"""Audio destinations for the streaming client.

A sink receives PCM16 blocks in playback order and owns exactly one concern:
moving bytes out.  Playback *pacing* is the client's job (see
``JitterBuffer``/``FramePacer``), so a file sink and a device sink are
interchangeable and the same code path can be benchmarked without a sound card.

``sounddevice`` is imported lazily: it needs a native PortAudio library and must
not become an install requirement for a WAV-producing or headless workflow.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from types import TracebackType


class AudioSink(ABC):
    """Sequential PCM16 destination."""

    #: Declared rate, or ``None`` for a sink that learns it from the handshake
    #: (a file sink can do that; an already-open device cannot).
    sample_rate: int | None

    @abstractmethod
    def write(self, pcm: bytes) -> None:
        """Accept one block of mono PCM16 audio."""

    def flush(self) -> None:
        """Block until everything written so far has left the sink."""

    def close(self) -> None:
        """Release resources; must be idempotent."""

    def __enter__(self) -> "AudioSink":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class NullSink(AudioSink):
    """Fast sink used by benchmarks: counts samples, plays nothing."""

    def __init__(self, sample_rate: int) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        self.sample_rate = sample_rate
        self.samples_written = 0
        self.blocks = 0
        self._closed = False

    def write(self, pcm: bytes) -> None:
        if self._closed:
            raise RuntimeError("Sink is closed.")
        if len(pcm) % 2:
            raise ValueError("PCM16 payload must have an even byte length.")
        self.samples_written += len(pcm) // 2
        self.blocks += 1

    def close(self) -> None:
        self._closed = True


class WavFileSink(AudioSink):
    """Write mono PCM16 to a WAV file, tolerant to a late sample-rate discovery."""

    def __init__(self, path: str | Path, sample_rate: int | None = None) -> None:
        if sample_rate is not None and sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        self.path = Path(path)
        self._sample_rate = sample_rate
        self._handle: wave.Wave_write | None = None
        self._closed = False

    @property
    def sample_rate(self) -> int | None:  # type: ignore[override]
        """``None`` until the server handshake binds the real rate."""

        return self._sample_rate

    def bind_sample_rate(self, sample_rate: int) -> None:
        """Set the rate from the server handshake before the first write."""

        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if self._handle is not None:
            raise RuntimeError("Sample rate is already fixed by the WAV header.")
        if self._sample_rate is not None and self._sample_rate != sample_rate:
            raise ValueError(
                f"Sink was configured for {self._sample_rate} Hz but the stream is "
                f"{sample_rate} Hz."
            )
        self._sample_rate = sample_rate

    def write(self, pcm: bytes) -> None:
        if self._closed:
            raise RuntimeError("Sink is closed.")
        if len(pcm) % 2:
            raise ValueError("PCM16 payload must have an even byte length.")
        if self._handle is None:
            if self._sample_rate is None:
                raise RuntimeError("Sample rate must be bound before writing audio.")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = wave.open(str(self.path), "wb")
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(self._sample_rate)
            self._handle = handle
        if pcm:
            self._handle.writeframes(pcm)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._handle is not None:
            self._handle.close()
            self._handle = None


class SoundDeviceSink(AudioSink):
    """Real-time playback through PortAudio with a bounded sample ring.

    ``write`` blocks when the device buffer is full.  That is the intended
    backpressure: the caller is driving playback from an audio clock, and letting
    writes return immediately would grow an invisible backlog whose latency is
    impossible to reason about.
    """

    def __init__(
        self,
        sample_rate: int,
        *,
        blocksize: int = 512,
        device: int | str | None = None,
        buffer_seconds: float = 0.5,
        latency: str = "low",
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if blocksize <= 0:
            raise ValueError("blocksize must be positive.")
        if buffer_seconds <= 0:
            raise ValueError("buffer_seconds must be positive.")
        try:
            import sounddevice  # noqa: F401  (probe import; native dep)
        except OSError as error:  # pragma: no cover - depends on the host
            raise RuntimeError(
                "Real-time playback needs PortAudio. Install it with "
                "`pip install my-tts[client]` and make sure a PortAudio "
                "library is available for this platform."
            ) from error

        import numpy as np
        import sounddevice as sd

        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self._np = np
        self._capacity = max(blocksize, int(sample_rate * buffer_seconds))
        self._chunks: queue.Queue[bytes | None] = queue.Queue()
        self._pending = bytearray()
        self._lock = threading.Lock()
        self._closed = False
        self._underruns = 0
        self._stream = sd.RawOutputStream(
            samplerate=sample_rate,
            blocksize=blocksize,
            channels=1,
            dtype="int16",
            device=device,
            latency=latency,
            callback=self._callback,
        )
        self._stream.start()

    @property
    def underruns(self) -> int:
        """Number of device callbacks that received less than ``blocksize``."""

        return self._underruns

    def write(self, pcm: bytes) -> None:
        if self._closed:
            raise RuntimeError("Sink is closed.")
        if len(pcm) % 2:
            raise ValueError("PCM16 payload must have an even byte length.")
        with self._lock:
            self._pending.extend(pcm)
            while self._pending:
                take = min(self.blocksize * 2, len(self._pending))
                # Keep whole samples: an odd byte would desynchronise the stream.
                take -= take % 2
                block = bytes(self._pending[:take])
                del self._pending[:take]
                self._chunks.put(block)

    def flush(self) -> None:
        # The device queue drains asynchronously; block until its backlog is gone
        # so a caller that closes immediately after the last write keeps the tail.
        self._chunks.join()

    def _callback(self, outdata, frames: int, time_info, status) -> None:  # pragma: no cover
        if status:
            self._underruns += 1
        try:
            block = self._chunks.get_nowait()
        except queue.Empty:
            block = None
        if block is None:
            self._underruns += 1
            outdata[:] = b"\x00\x00" * frames
            return
        needed = frames * 2
        if len(block) < needed:
            self._underruns += 1
            block = block + b"\x00\x00" * ((needed - len(block)) // 2)
        outdata[:] = block[:needed]
        self._chunks.task_done()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):  # pragma: no cover - device teardown
            self._stream.stop()
        with contextlib.suppress(Exception):  # pragma: no cover
            self._stream.close()


def create_sink(kind: str, *, sample_rate: int | None, wav_path: str | Path | None) -> AudioSink:
    """Build a sink from a CLI-style ``--sink`` selector."""

    if kind == "playback":
        if sample_rate is None:
            raise ValueError("Playback requires a known sample rate.")
        return SoundDeviceSink(sample_rate)
    if kind == "wav":
        if wav_path is None:
            raise ValueError("The WAV sink requires an output path.")
        return WavFileSink(wav_path, sample_rate)
    if kind == "null":
        if sample_rate is None:
            raise ValueError("The null sink requires a known sample rate.")
        return NullSink(sample_rate)
    raise ValueError(f"Unknown sink kind: {kind!r}.")
