"""End-to-end streaming client: transport, jitter buffer and paced playback.

Threading model
---------------
Playback is driven by one asyncio task formed from two concurrent duties:

1. a **transport** duty that reads frames off the WebSocket, decodes them and
   pushes them into the :class:`JitterBuffer` as soon as they arrive;
2. a **playback** duty that pulls in-order packets and hands them to the sink at
   the rate of an audio clock (:class:`FramePacer`).

They must be separate tasks.  If a single loop read a frame and then wrote it,
the read would stall for the whole duration of the write (up to a full chunk), so
a jittery network could not be absorbed at all - the buffer would always be
empty exactly when a gap arrives.

``sounddevice`` sinks do their own hardware scheduling, so for those the pacer is
disabled and writes block on the device instead (PortAudio provides the clock).
A file or null sink is paced explicitly, which is what keeps a benchmark
representative of real-time playback.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from my_tts.client.jitter import FramePacer, JitterBuffer, JitterStats, PCM16Frame
from my_tts.client.protocol import (
    ClientProtocolError,
    HandshakeInfo,
    ServerEnd,
    ServerError,
    ServerStart,
    build_cancel,
    build_request,
    decode_binary_frame,
    parse_server_message,
)
from my_tts.client.sinks import AudioSink, NullSink, WavFileSink

LOGGER = logging.getLogger("my_tts.client")

#: How long the transport may wait for the handshake before giving up.
HANDSHAKE_TIMEOUT_S = 10.0
#: Granularity of the playback clock while waiting for buffered audio.
PLAYBACK_TICK_S = 0.01


@dataclass(frozen=True, slots=True)
class StreamResult:
    """Client-side measurements for one request.

    ``first_audio_ms`` is measured from "request text submitted" to "first PCM
    block handed to the sink".  It is the only latency number a user actually
    perceives, so it is reported next to the server's own ``first_packet_ms``.
    """

    request_id: str | None
    text: str
    sample_rate: int
    samples_written: int
    server: ServerEnd | None
    stats: JitterStats
    first_packet_ms: float | None
    first_audio_ms: float | None
    completed_ms: float
    underruns: int
    is_realtime: bool
    cancelled: bool = False
    error: str | None = None

    @property
    def audio_seconds(self) -> float:
        return self.samples_written / self.sample_rate

    @property
    def realtime_factor(self) -> float:
        """Synthesis wall time divided by audio duration; lower is better."""

        if self.audio_seconds <= 0:
            return float("inf")
        return (self.completed_ms / 1000.0) / self.audio_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "text": self.text,
            "sample_rate": self.sample_rate,
            "samples_written": self.samples_written,
            "audio_seconds": self.audio_seconds,
            "first_packet_ms": self.first_packet_ms,
            "first_audio_ms": self.first_audio_ms,
            "completed_ms": self.completed_ms,
            "realtime_factor": self.realtime_factor,
            "underruns": self.underruns,
            "is_realtime": self.is_realtime,
            "cancelled": self.cancelled,
            "error": self.error,
            "jitter": {
                "received": self.stats.received,
                "played": self.stats.played,
                "duplicates": self.stats.duplicates,
                "late": self.stats.late,
                "skipped": self.stats.skipped,
                "max_reorder_lag": self.stats.max_reorder_lag,
                "max_fill": self.stats.max_fill,
            },
            "server": None
            if self.server is None
            else {
                "first_packet_ms": self.server.first_packet_ms,
                "completed_ms": self.server.completed_ms,
                "chunk_count": self.server.chunk_count,
                "error": self.server.error,
            },
        }


@dataclass(slots=True)
class _RunState:
    handshake: HandshakeInfo | None = None
    start: ServerStart | None = None
    end: ServerEnd | None = None
    protocol_error: ClientProtocolError | None = None
    cancelled: bool = False
    first_packet_ms: float | None = None
    first_audio_ms: float | None = None
    samples_written: int = 0
    fatal: list[str] = field(default_factory=list)


class StreamingTTSClient:
    """One reusable WebSocket connection to the streaming endpoint."""

    def __init__(
        self,
        url: str = "ws://127.0.0.1:8000/tts/stream",
        *,
        jitter_ms: float = 80.0,
        max_gap_wait_ms: float = 60.0,
        connect_timeout_s: float = 10.0,
        receive_timeout_s: float = 60.0,
        additional_headers: dict[str, str] | None = None,
    ) -> None:
        if jitter_ms < 0 or max_gap_wait_ms < 0:
            raise ValueError("Buffer timings cannot be negative.")
        if connect_timeout_s <= 0 or receive_timeout_s <= 0:
            raise ValueError("Timeouts must be positive.")
        self.url = url
        self.requested_jitter_ms = jitter_ms
        self.max_gap_wait_ms = max_gap_wait_ms
        self.connect_timeout_s = connect_timeout_s
        self.receive_timeout_s = receive_timeout_s
        self.additional_headers = additional_headers
        self._websocket: Any = None
        self.handshake: HandshakeInfo | None = None

    # --------------------------------------------------------------- lifecycle
    async def __aenter__(self) -> "StreamingTTSClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        await self.close()

    async def connect(self) -> HandshakeInfo:
        """Open the socket and validate the server handshake."""

        if self._websocket is not None:
            raise RuntimeError("Client is already connected.")

        from websockets.asyncio.client import connect  # local import: optional dep

        self._websocket = await asyncio.wait_for(
            connect(
                self.url,
                additional_headers=self.additional_headers,
                max_size=None,
            ),
            timeout=self.connect_timeout_s,
        )
        try:
            raw = await asyncio.wait_for(
                self._websocket.recv(), timeout=HANDSHAKE_TIMEOUT_S
            )
        except asyncio.TimeoutError as error:
            await self.close()
            raise ClientProtocolError("Server did not send a handshake.") from error
        if isinstance(raw, bytes):
            await self.close()
            raise ClientProtocolError("Handshake must be a JSON text message.")
        message = parse_server_message(raw)
        if not isinstance(message, HandshakeInfo):
            await self.close()
            raise ClientProtocolError(
                f"Expected a 'ready' handshake, received {type(message).__name__}."
            )
        self.handshake = message
        return message

    async def close(self) -> None:
        websocket, self._websocket = self._websocket, None
        self.handshake = None
        if websocket is not None:
            with contextlib.suppress(Exception):
                await websocket.close()

    # -------------------------------------------------------------- requests
    async def synthesize(
        self,
        text: str,
        sink: AudioSink,
        *,
        on_first_audio: Any = None,
    ) -> StreamResult:
        """Synthesize ``text`` into ``sink``; returns client-side measurements."""

        if not text.strip():
            raise ValueError("Synthesis requires non-empty text.")
        if self._websocket is None or self.handshake is None:
            raise RuntimeError("Client is not connected; call connect() first.")

        handshake = self.handshake
        if isinstance(sink, WavFileSink):
            sink.bind_sample_rate(handshake.sample_rate)
        elif sink.sample_rate is not None and sink.sample_rate != handshake.sample_rate:
            raise ValueError(
                f"Sink expects {sink.sample_rate} Hz but the server streams "
                f"{handshake.sample_rate} Hz."
            )

        buffer = JitterBuffer(
            prebuffer=handshake.prebuffer_chunks,
            max_wait_ms=self.max_gap_wait_ms,
        )
        state = _RunState()
        # The device clock belongs to PortAudio for a real device; every other
        # sink is paced from a monotonic clock so playback matches real time.
        is_realtime = type(sink).__name__ == "SoundDeviceSink"
        pacer = FramePacer(handshake.sample_rate, prebuffer_seconds=0.0)
        loop = asyncio.get_running_loop()
        submitted_at = time.perf_counter()

        await self._websocket.send(build_request(text))
        reader = asyncio.create_task(self._transport(buffer, state))
        try:
            await asyncio.wait_for(
                self._playback(buffer, sink, pacer, state, loop, submitted_at, is_realtime),
                timeout=self.receive_timeout_s,
            )
        except asyncio.TimeoutError:
            state.fatal.append("client receive timeout")
            with contextlib.suppress(Exception):
                await self._websocket.send(build_cancel(state.start.request_id if state.start else None))
            state.cancelled = True
        finally:
            reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader
            if not is_realtime:
                sink.flush()

        if state.protocol_error is not None:
            error = str(state.protocol_error)
        elif state.end is not None and state.end.error:
            error = state.end.error
        elif not state.cancelled and state.end is None:
            error = state.fatal[0] if state.fatal else "stream ended without an 'end' message"
        else:
            error = state.fatal[0] if state.fatal else None

        return StreamResult(
            request_id=None if state.start is None else state.start.request_id,
            text=text,
            sample_rate=handshake.sample_rate,
            samples_written=state.samples_written,
            server=state.end,
            stats=buffer.stats(),
            first_packet_ms=state.first_packet_ms,
            first_audio_ms=state.first_audio_ms,
            completed_ms=(time.perf_counter() - submitted_at) * 1000.0,
            underruns=getattr(sink, "underruns", 0),
            is_realtime=is_realtime,
            cancelled=state.cancelled,
            error=error,
        )

    # -------------------------------------------------------------- internals
    async def _transport(self, buffer: JitterBuffer, state: _RunState) -> None:
        """Read frames until ``end``/error; the only reader of the socket."""

        assert self._websocket is not None
        try:
            while True:
                message = await self._websocket.recv()
                if isinstance(message, bytes):
                    seq, is_final, pcm = decode_binary_frame(message)
                    if is_final:
                        # A terminal frame carries no audio; the following control
                        # message owns completion, so no packet is inserted and
                        # the reader keeps going to receive that message.
                        continue
                    try:
                        buffer.push(PCM16Frame(seq=seq, pcm=pcm))
                    except BufferError as error:
                        # Playback stalled: stop reading rather than buffering the
                        # whole utterance in memory. TCP backpressure follows.
                        LOGGER.warning("Jitter buffer overflow: %s", error)
                        return
                    continue

                parsed = parse_server_message(message)
                if isinstance(parsed, ServerStart):
                    state.start = parsed
                elif isinstance(parsed, ServerError):
                    if parsed.code == "cancelled":
                        state.cancelled = True
                    else:
                        state.fatal.append(f"{parsed.code}: {parsed.message}")
                    buffer.end_stream()
                    return
                elif isinstance(parsed, ServerEnd):
                    state.end = parsed
                    buffer.end_stream()
                    return
                else:  # pragma: no cover - the handshake is read in connect()
                    raise ClientProtocolError("Unexpected second handshake.")
        except asyncio.CancelledError:
            raise
        except ClientProtocolError as error:
            state.protocol_error = error
            buffer.end_stream()
        except Exception as error:  # connection reset, decode error, ...
            state.fatal.append(f"{type(error).__name__}: {error}")
            buffer.end_stream()

    async def _playback(
        self,
        buffer: JitterBuffer,
        sink: AudioSink,
        pacer: FramePacer,
        state: _RunState,
        loop: asyncio.AbstractEventLoop,
        submitted_at: float,
        is_realtime: bool,
    ) -> None:
        """Drain the jitter buffer into the sink at an audio-clock rate."""

        last_progress = time.monotonic()
        while True:
            frame = await loop.run_in_executor(None, self._pull, buffer)
            if frame is None:
                if state.cancelled or state.protocol_error is not None or state.fatal:
                    return
                if state.end is not None and state.end.error:
                    # The server reported a failure in its ``end`` message: there
                    # is no audio to wait for, so stop instead of draining.
                    return
                if buffer.ended and buffer.pending == 0:
                    return
                if time.monotonic() - last_progress > self.receive_timeout_s:
                    state.fatal.append("no audio progressed before the receive timeout")
                    return
                await asyncio.sleep(PLAYBACK_TICK_S)
                continue

            now = time.monotonic()
            last_progress = now
            if state.first_packet_ms is None:
                state.first_packet_ms = (time.perf_counter() - submitted_at) * 1000.0
            if state.first_audio_ms is None:
                state.first_audio_ms = (time.perf_counter() - submitted_at) * 1000.0
                # The pacer maps "samples written" onto an audio clock.  Starting
                # it at the present instant would make the first block overdue by
                # its own length, so every subsequent block would also be overdue
                # and the whole utterance would be written in a few milliseconds -
                # it would still finish, just not at playback speed.  Backdating
                # the clock by one block gives the first block zero wait and every
                # later block a slot after its predecessor, so total wall time
                # equals audio duration.
                pacer.start(now - frame.samples / pacer.sample_rate)
            if is_realtime:
                # PortAudio owns the clock; a full device buffer blocks here.
                await loop.run_in_executor(None, sink.write, frame.pcm)
            else:
                # Pace against a monotonic clock so a headless benchmark reflects
                # real-time playback, bounded so a slow sink cannot drift forever.
                due = pacer.frames_due()
                if due > 0:
                    await asyncio.sleep(min(due / pacer.sample_rate, 4 * PLAYBACK_TICK_S))
                await loop.run_in_executor(None, sink.write, frame.pcm)
            pacer.record(frame.samples)
            state.samples_written += frame.samples

    @staticmethod
    def _pull(buffer: JitterBuffer) -> PCM16Frame | None:
        """Blocking pull used from an executor thread (never on the loop).

        Non-blocking whenever a packet is ready, so extra copies never delay
        draining a full buffer; it only parks a bounded time for a gap.
        """

        if buffer.ready():
            return buffer.pop()
        return buffer.wait_for_seq(PLAYBACK_TICK_S * 2)


async def synthesize_to_wav(
    text: str,
    path: str | Path,
    *,
    url: str = "ws://127.0.0.1:8000/tts/stream",
    **client_kwargs: Any,
) -> StreamResult:
    """One-shot helper: stream ``text`` into a WAV file and return measurements."""

    async with StreamingTTSClient(url, **client_kwargs) as client:
        assert client.handshake is not None
        sink = WavFileSink(path, client.handshake.sample_rate)
        try:
            return await client.synthesize(text, sink)
        finally:
            sink.close()


async def benchmark_playback(
    text: str,
    *,
    url: str = "ws://127.0.0.1:8000/tts/stream",
    **client_kwargs: Any,
) -> StreamResult:
    """Stream ``text`` into a null sink, exercising the paced playback path."""

    async with StreamingTTSClient(url, **client_kwargs) as client:
        assert client.handshake is not None
        return await client.synthesize(text, NullSink(client.handshake.sample_rate))
