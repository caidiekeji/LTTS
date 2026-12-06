"""End-to-end client tests against a real FastAPI/WebSocket server.

These tests run the actual server app over a loopback socket, so the client's
framing, jitter buffer and playback path are exercised against the production
wire format rather than a hand-written stub.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
import wave

import pytest
import uvicorn

from my_tts.client.jitter import JitterBuffer, PCM16Frame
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
from my_tts.client.sinks import NullSink, WavFileSink
from my_tts.client.streaming import StreamingTTSClient
from my_tts.service.app import create_app
from my_tts.service.session import SessionOptions
from tests.service_fixtures import service_pipelines

pytest.importorskip("websockets")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Server:
    """Run uvicorn in a background thread and expose a loopback websocket URL."""

    def __init__(self, *, empty_splits: bool = False) -> None:
        self.pipelines, self.created = service_pipelines(empty_splits=empty_splits)
        self.options = SessionOptions(chunk_frames=4, overlap_frames=1, queue_maxsize=4)
        self.app = create_app(self.pipelines, self.options)
        self.port = _free_port()
        config = uvicorn.Config(
            self.app,
            host="127.0.0.1",
            port=self.port,
            log_level="warning",
            lifespan="on",
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/tts/stream"

    def __enter__(self) -> "_Server":
        self.thread.start()
        deadline = time.monotonic() + 15.0
        while not self.server.started:
            if time.monotonic() > deadline:  # pragma: no cover - environment failure
                raise RuntimeError("Test server did not start.")
            time.sleep(0.01)
        return self

    def __exit__(self, *_: object) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=15.0)
        self.pipelines.close()


@pytest.fixture()
def server() -> _Server:
    with _Server() as instance:
        yield instance


# --------------------------------------------------------------------- protocol
def test_handshake_rejects_an_unknown_protocol_version() -> None:
    payload = (
        '{"type":"ready","protocol_version":2,"sample_rate":22050,'
        '"sample_format":"pcm_s16le","channels":1,"chunk_frames":20,'
        '"hop_length":256,"chunk_duration_ms":232.199,"prebuffer_chunks":2,'
        '"frame_layout":"x"}'
    )
    with pytest.raises(ClientProtocolError, match="not supported"):
        parse_server_message(payload)


def test_handshake_rejects_a_inconsistent_chunk_duration() -> None:
    payload = (
        '{"type":"ready","protocol_version":1,"sample_rate":22050,'
        '"sample_format":"pcm_s16le","channels":1,"chunk_frames":20,'
        '"hop_length":256,"chunk_duration_ms":20.0,"prebuffer_chunks":2,'
        '"frame_layout":"x"}'
    )
    with pytest.raises(ClientProtocolError, match="disagrees"):
        parse_server_message(payload)


def test_handshake_rejects_non_pcm16_and_stereo() -> None:
    base = {
        "type": "ready",
        "protocol_version": 1,
        "sample_rate": 22050,
        "sample_format": "pcm_f32le",
        "channels": 1,
        "chunk_frames": 20,
        "hop_length": 256,
        "chunk_duration_ms": 232.199,
        "prebuffer_chunks": 2,
        "frame_layout": "x",
    }
    import json

    with pytest.raises(ClientProtocolError, match="sample_format"):
        parse_server_message(json.dumps(base))
    with pytest.raises(ClientProtocolError, match="mono"):
        parse_server_message(json.dumps({**base, "sample_format": "pcm_s16le", "channels": 2}))


def test_control_messages_round_trip_with_the_server_encoder() -> None:
    from my_tts.service.protocol import handshake as server_handshake

    info = parse_server_message(
        server_handshake(24000, chunk_frames=10, hop_length=240, prebuffer_chunks=3)
    )
    assert isinstance(info, HandshakeInfo)
    assert (info.sample_rate, info.chunk_frames, info.hop_length) == (24000, 10, 240)
    assert info.bytes_per_chunk == 10 * 240 * 2
    assert info.chunk_duration_ms == pytest.approx(100.0)

    assert isinstance(parse_server_message('{"type":"start","request_id":"r1"}'), ServerStart)
    end = parse_server_message(
        '{"type":"end","first_packet_ms":12.5,"completed_ms":100.0,'
        '"chunk_count":3,"cancelled":false,"error":null}'
    )
    assert isinstance(end, ServerEnd) and end.chunk_count == 3 and end.error is None
    error = parse_server_message('{"type":"error","code":"busy","message":"no"}')
    assert isinstance(error, ServerError) and error.code == "busy"


def test_binary_frame_decoding_rejects_a_declared_length_mismatch() -> None:
    from my_tts.service.protocol import AudioFrame

    encoded = AudioFrame(seq=1, is_final=False, pcm=b"\x00\x00").encode()
    assert decode_binary_frame(encoded) == (1, False, b"\x00\x00")
    with pytest.raises(ClientProtocolError, match="declares"):
        decode_binary_frame(encoded + b"\x00\x00")


def test_request_builders_are_utf8_json() -> None:
    import json

    assert json.loads(build_request("你好")) == {"type": "tts", "text": "你好"}
    assert json.loads(build_cancel()) == {"type": "cancel"}
    assert json.loads(build_cancel("req-1")) == {"type": "cancel", "request_id": "req-1"}


# ------------------------------------------------------------------- end to end
def test_client_streams_ordered_chunks_into_a_wav_file(server: _Server, tmp_path) -> None:
    text = "单元一|单元二|单元三"
    result = asyncio.run(_synthesize(server.url, text, tmp_path / "out.wav"))

    assert result.error is None, result.error
    assert result.cancelled is False
    assert result.request_id is not None
    assert result.server is not None and result.server.chunk_count > 0
    # The fixture vocoder emits zeros, so nothing is truncated at the end: the
    # client must have written every packet the server sent.
    assert result.stats.received == result.stats.played
    assert result.stats.played == result.server.chunk_count
    assert result.stats.late == 0 and result.stats.skipped == 0
    assert result.samples_written > 0
    assert result.first_audio_ms is not None and result.first_packet_ms is not None
    assert result.first_audio_ms >= result.first_packet_ms

    with wave.open(str(tmp_path / "out.wav"), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 22050
        assert handle.getnframes() == result.samples_written


async def _synthesize(url: str, text: str, path, **kwargs):
    from my_tts.client.streaming import synthesize_to_wav

    return await synthesize_to_wav(text, path, url=url, **kwargs)


def test_paced_playback_follows_the_audio_clock(server: _Server) -> None:
    """A headless sink must still be throttled to playback speed.

    Regression: the pacer used to be started at the instant the first block
    arrived, which made that block overdue by its own length.  Every later block
    was therefore also overdue, and the whole utterance was written in a few
    milliseconds.  Nothing failed - the bytes and the frame count were right - so
    a benchmark reported an RTF far below what real playback could achieve, and a
    ``--max-first-audio-ms`` style budget would have been measured against a
    client that never actually waited.

    The fixture pipeline produces four mel frames per unit at hop 256, so the
    audio duration is known exactly and the wall clock is checked against it.
    """

    async def run():
        async with StreamingTTSClient(server.url) as client:
            assert client.handshake is not None
            return await client.synthesize("a|b", NullSink(client.handshake.sample_rate))

    result = asyncio.run(run())

    assert result.error is None, result.error
    assert result.is_realtime is False
    audio_ms = result.audio_seconds * 1000.0
    assert audio_ms > 50.0, "the fixture must last long enough to time a clock"
    # Playback cannot complete meaningfully before the audio would have played.
    # A loose lower bound keeps this stable on a loaded CI machine while still
    # rejecting the "write everything at once" behaviour by two orders of
    # magnitude.
    assert result.completed_ms >= audio_ms * 0.8


def test_client_reports_a_server_side_rejection(server: _Server) -> None:
    async def run():
        async with StreamingTTSClient(server.url) as client:
            # A blank request is rejected by the server with a protocol error.
            return await client.synthesize("   ", NullSink(22050))

    with pytest.raises(ValueError, match="non-empty"):
        asyncio.run(run())


def test_client_surfaces_no_speakable_text_as_an_error() -> None:
    with _Server(empty_splits=True) as server:
        async def run():
            async with StreamingTTSClient(server.url) as client:
                return await client.synthesize(
                    "anything", NullSink(client.handshake.sample_rate)
                )

        result = asyncio.run(run())

    assert result.error is not None
    assert "No speakable text" in result.error


def test_client_rejects_a_sink_rate_that_differs_from_the_handshake(server: _Server) -> None:
    async def run():
        async with StreamingTTSClient(server.url) as client:
            return await client.synthesize("a|b", WavFileSink("unused.wav", 16000))

    with pytest.raises(ValueError, match="16000 Hz"):
        asyncio.run(run())


def test_wav_sink_binds_the_rate_lazily_and_validates_odd_payloads(tmp_path) -> None:
    sink = WavFileSink(tmp_path / "later.wav")
    assert sink.sample_rate is None
    with pytest.raises(RuntimeError, match="bound before"):
        sink.write(b"\x00\x00")
    sink.bind_sample_rate(16000)
    with pytest.raises(ValueError, match="even byte"):
        sink.write(b"\x00")
    sink.write(b"\x00\x00" * 10)
    sink.close()
    sink.close()  # idempotent

    with wave.open(str(tmp_path / "later.wav"), "rb") as handle:
        assert handle.getframerate() == 16000
        assert handle.getnframes() == 10


def test_jitter_buffer_rejects_a_prebuffer_larger_than_the_fill_limit() -> None:
    with pytest.raises(ValueError, match="max_fill"):
        JitterBuffer(prebuffer=8, max_fill=4)


def test_pcm16_frame_bytes_survive_a_transport_round_trip() -> None:
    frame = PCM16Frame(seq=7, pcm=bytes(range(0, 40)))
    assert frame.samples == 20
    assert frame.pcm[0] == 0 and len(frame.pcm) % 2 == 0
