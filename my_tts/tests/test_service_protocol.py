"""Strict wire-protocol tests for audio frames and control messages."""

import json
import struct

import pytest

from my_tts.service.protocol import (
    AudioFrame,
    ProtocolError,
    decode_control,
    encode_control,
    handshake,
    parse_cancel,
    parse_request,
)


def test_audio_frame_layout_is_little_endian_and_exact() -> None:
    frame = AudioFrame(seq=3, is_final=False, pcm=b"\x01\x00\xff\x7f")

    encoded = frame.encode()

    assert len(encoded) == 9 + 4
    seq, is_final, pcm_len = struct.unpack("<IBI", encoded[:9])
    assert (seq, is_final, pcm_len) == (3, 0, 4)
    assert AudioFrame.decode(encoded) == frame


def test_terminal_frame_requires_empty_pcm() -> None:
    with pytest.raises(ProtocolError, match="empty PCM"):
        AudioFrame.decode(struct.pack("<IBI", 0, 1, 2) + b"\x00\x00")


def test_truncated_or_overlong_frame_is_rejected() -> None:
    valid = AudioFrame(seq=0, is_final=False, pcm=b"\x00\x00").encode()
    with pytest.raises(ProtocolError, match="shorter than its header"):
        AudioFrame.decode(valid[:5])
    with pytest.raises(ProtocolError, match="does not match"):
        AudioFrame.decode(valid + b"\x00")
    with pytest.raises(ProtocolError, match="even byte"):
        AudioFrame(seq=0, is_final=False, pcm=b"\x00")


def test_invalid_is_final_flag_is_rejected() -> None:
    data = struct.pack("<IBI", 0, 2, 0)
    with pytest.raises(ProtocolError, match="is_final"):
        AudioFrame.decode(data)


def test_handshake_reports_required_sample_rate() -> None:
    payload = json.loads(
        handshake(22050, chunk_frames=20, hop_length=256, prebuffer_chunks=2)
    )

    assert payload["sample_rate"] == 22050
    assert payload["sample_format"] == "pcm_s16le"
    assert payload["channels"] == 1
    assert payload["type"] == "ready"
    assert "seq:u32le" in payload["frame_layout"]


def test_request_validation_rejects_bad_payloads() -> None:
    text = parse_request({"type": "tts", "text": "你好 world"})
    assert text == "你好 world"

    with pytest.raises(ProtocolError, match="blank"):
        parse_request({"type": "tts", "text": "  "})
    with pytest.raises(ProtocolError, match="unknown fields"):
        parse_request({"type": "tts", "text": "a", "speed": 1.2})
    with pytest.raises(ProtocolError, match="string"):
        parse_request({"type": "tts", "text": 5})


def test_control_json_is_strict() -> None:
    with pytest.raises(ProtocolError, match="UTF-8"):
        decode_control(b"\xff\xfe")
    with pytest.raises(ProtocolError, match="JSON"):
        decode_control(b"{")
    with pytest.raises(ProtocolError, match="JSON object"):
        decode_control(b"[]")
    with pytest.raises(ProtocolError, match="'type'"):
        decode_control(b"{}")


def test_cancel_allows_optional_request_id() -> None:
    assert parse_cancel({"type": "cancel"}) is None
    assert parse_cancel({"type": "cancel", "request_id": "req-1"}) == "req-1"
    with pytest.raises(ProtocolError, match="string"):
        parse_cancel({"type": "cancel", "request_id": 1})
    assert encode_control({"type": "x"}) == '{"type":"x"}'
