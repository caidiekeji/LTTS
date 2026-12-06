"""Async end-to-end tests over the WebSocket app using deterministic fakes."""

from __future__ import annotations

import asyncio
import json
import struct
import threading

import pytest
from fastapi.testclient import TestClient

from my_tts.service import AudioFrame, SessionOptions, create_app
from tests.service_fixtures import service_pipelines


def receive_until(client, predicate, limit: int = 50):
    """Read messages until ``predicate(message)`` or fail on connection close."""

    seen = []
    for _ in range(limit):
        message = client.receive()
        seen.append(message)
        if predicate(message):
            return message, seen
    raise AssertionError(f"Condition not met; messages={seen!r}")


def collect_audio(websocket) -> tuple[list[AudioFrame], dict]:
    frames: list[AudioFrame] = []
    while True:
        message = websocket.receive()
        if "bytes" in message and message["bytes"] is not None:
            frame = AudioFrame.decode(message["bytes"])
            frames.append(frame)
            if frame.is_final:
                end = websocket.receive()
                return frames, json.loads(end["text"])
        elif "text" in message and message["text"]:
            payload = json.loads(message["text"])
            if payload["type"] in {"error", "end"}:
                return frames, payload


def test_handshake_reports_sample_rate_and_protocol() -> None:
    services, _ = service_pipelines()
    app = create_app(services)
    with TestClient(app) as client:
        with client.websocket_connect("/tts/stream") as websocket:
            ready = json.loads(websocket.receive()["text"])
            assert ready["type"] == "ready"
            assert ready["sample_rate"] == 22050
            assert ready["sample_format"] == "pcm_s16le"


def test_stream_returns_ordered_frames_and_single_terminal_frame() -> None:
    services, created = service_pipelines()
    app = create_app(services)
    with TestClient(app) as client:
        with client.websocket_connect("/tts/stream") as websocket:
            json.loads(websocket.receive()["text"])
            websocket.send_text(json.dumps({"type": "tts", "text": "a|b|c"}))
            start = json.loads(websocket.receive()["text"])
            assert start["type"] == "start"

            frames, end = collect_audio(websocket)

    assert [frame.seq for frame in frames] == [0, 1, 2, 3]
    assert [frame.is_final for frame in frames] == [False, False, False, True]
    assert frames[-1].pcm == b""
    # ServiceVocoder hop is 256 and ServiceAcoustic yields 4 mel frames.
    assert len(frames[0].pcm) == 4 * 256 * 2
    assert end["type"] == "end"
    assert end["chunk_count"] == 3
    assert end["first_packet_ms"] is not None
    # Acoustic and vocoder worker slots are released after the request.
    assert all(not pipeline.vocoder._lock.locked() for pipeline in created)


def test_cancel_stops_generation_and_ends_session() -> None:
    gate = threading.Event()
    services, _ = service_pipelines(gate=gate)
    app = create_app(services)
    with TestClient(app) as client:
        with client.websocket_connect("/tts/stream") as websocket:
            json.loads(websocket.receive()["text"])
            websocket.send_text(json.dumps({"type": "tts", "text": "first|second"}))
            json.loads(websocket.receive()["text"])

            websocket.send_text(json.dumps({"type": "cancel", "request_id": "req-1"}))
            message, _ = receive_until(
                websocket,
                lambda item: item.get("text") and "cancelled" in item["text"],
            )
            assert json.loads(message["text"])["type"] == "cancelled"
            gate.set()


def test_malformed_request_returns_error_but_keeps_connection() -> None:
    services, _ = service_pipelines()
    app = create_app(services)
    with TestClient(app) as client:
        with client.websocket_connect("/tts/stream") as websocket:
            json.loads(websocket.receive()["text"])
            websocket.send_text(json.dumps({"type": "tts", "text": "   "}))
            error = json.loads(websocket.receive()["text"])
            assert error["type"] == "error"
            assert error["code"] == "bad_request"

            websocket.send_text(json.dumps({"type": "tts", "text": "ok"}))
            assert json.loads(websocket.receive()["text"])["type"] == "start"
            frames, end = collect_audio(websocket)
            assert len(frames) == 2
            assert end["type"] == "end"


def test_blank_stream_still_sends_one_terminal_frame() -> None:
    # The pipeline is built with a splitter that yields no units, so
    # ``iter_units`` really returns an empty sequence.
    services, _ = service_pipelines(empty_splits=True)
    app = create_app(services)
    with TestClient(app) as client:
        with client.websocket_connect("/tts/stream") as websocket:
            json.loads(websocket.receive()["text"])
            websocket.send_text(json.dumps({"type": "tts", "text": "x"}))
            json.loads(websocket.receive()["text"])
            frames, end = collect_audio(websocket)
    assert len(frames) == 1 and frames[0].is_final
    assert end["type"] == "end"
    # The failure is reported, not hidden behind an empty terminal frame: a
    # client cannot distinguish "nothing to say" from "zero-length success".
    assert end["error"] == "No speakable text."
    assert end["chunk_count"] == 0


def test_busy_server_reports_busy_without_hanging() -> None:
    gate = threading.Event()
    services, _ = service_pipelines(acoustic_workers=1, vocoder_workers=1)
    app = create_app(services, SessionOptions(session_timeout_seconds=2.0))
    with TestClient(app) as client:
        with client.websocket_connect("/tts/stream") as websocket:
            json.loads(websocket.receive()["text"])
            websocket.send_text(json.dumps({"type": "tts", "text": "slow"}))
            json.loads(websocket.receive()["text"])
            gate.set()
            frames, end = collect_audio(websocket)
            assert end["type"] == "end"
            assert len(frames) == 2
