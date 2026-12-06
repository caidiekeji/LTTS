"""Wire protocol for WebSocket control messages and binary audio frames.

Binary audio frame (little-endian, no alignment padding):

    offset  size  field
    0       4     sequence     uint32
    4       1     is_final     uint8 (0 or 1)
    5       4     pcm_len      uint32, byte length of PCM16 payload
    9       n     pcm          signed 16-bit mono PCM

Control messages travel as UTF-8 JSON text frames so they cannot collide with
audio framing.  Decoding is strict: unknown fields, inconsistent lengths and
invalid UTF-8 are rejected instead of being partially interpreted.
"""

from __future__ import annotations

import json
import struct
import unicodedata
from dataclasses import dataclass
from typing import Any, Literal, Mapping, TypeAlias

HEADER = struct.Struct("<IBI")
HEADER_SIZE = HEADER.size
MAX_PCM_BYTES = 1 << 20
MAX_TEXT_BYTES = 64 * 1024
MAX_TEXT_CHARS = 4000


class ProtocolError(ValueError):
    """Raised for malformed client frames or control messages."""


ControlMessage: TypeAlias = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class AudioFrame:
    seq: int
    is_final: bool
    pcm: bytes

    def __post_init__(self) -> None:
        if self.seq < 0:
            raise ProtocolError("Frame sequence number must be non-negative.")
        if len(self.pcm) % 2:
            raise ProtocolError("PCM16 payload must have an even byte length.")

    def encode(self) -> bytes:
        if len(self.pcm) > MAX_PCM_BYTES:
            raise ProtocolError("PCM payload exceeds the frame size limit.")
        return HEADER.pack(self.seq, int(self.is_final), len(self.pcm)) + self.pcm

    @classmethod
    def decode(cls, data: bytes) -> "AudioFrame":
        if len(data) < HEADER_SIZE:
            raise ProtocolError("Binary frame is shorter than its header.")
        seq, is_final, pcm_len = HEADER.unpack_from(data)
        if is_final not in (0, 1):
            raise ProtocolError("is_final must be 0 or 1.")
        if pcm_len > MAX_PCM_BYTES:
            raise ProtocolError("Declared PCM length exceeds the frame size limit.")
        if is_final and pcm_len:
            raise ProtocolError("A final frame must have an empty PCM payload.")
        if len(data) != HEADER_SIZE + pcm_len:
            raise ProtocolError("Frame length does not match the declared PCM length.")
        return cls(seq=seq, is_final=bool(is_final), pcm=data[HEADER_SIZE:])


def encode_control(message: Mapping[str, Any]) -> str:
    """Serialize a server control message as compact UTF-8 JSON."""

    return json.dumps(message, ensure_ascii=False, separators=(",", ":"))


def decode_control(data: bytes) -> ControlMessage:
    """Parse one client control message with explicit type validation."""

    if len(data) > MAX_TEXT_BYTES:
        raise ProtocolError("Text message exceeds the size limit.")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ProtocolError("Text message is not valid UTF-8.") from error
    try:
        message = json.loads(text)
    except json.JSONDecodeError as error:
        raise ProtocolError("Text message is not valid JSON.") from error
    if not isinstance(message, dict):
        raise ProtocolError("Control message must be a JSON object.")
    message_type = message.get("type")
    if not isinstance(message_type, str):
        raise ProtocolError("Control message requires a string 'type'.")
    return message


def parse_request(message: ControlMessage) -> str:
    """Validate and return text from a ``tts`` request message."""

    _require_keys(message, {"type", "text"}, "tts")
    if message["type"] != "tts":
        raise ProtocolError("Expected a 'tts' request message.")
    text = message["text"]
    if not isinstance(text, str):
        raise ProtocolError("'text' must be a string.")
    if not text.strip():
        raise ProtocolError("'text' cannot be blank.")
    if len(text) > MAX_TEXT_CHARS:
        raise ProtocolError(f"'text' exceeds {MAX_TEXT_CHARS} characters.")
    if any(unicodedata.category(char) == "Cs" for char in text):
        raise ProtocolError("'text' contains invalid surrogate code points.")
    return text


def parse_cancel(message: ControlMessage) -> str | None:
    """Return the optional request id from a ``cancel`` message."""

    # ``request_id`` is optional: a client may cancel whichever request is
    # currently in flight on its own connection.
    _require_keys(message, {"type"}, "cancel", optional={"request_id"})
    if message["type"] != "cancel":
        raise ProtocolError("Expected a 'cancel' request message.")
    request_id = message.get("request_id")
    if request_id is not None and not isinstance(request_id, str):
        raise ProtocolError("'request_id' must be a string when present.")
    return request_id


def parse_eos(message: ControlMessage) -> None:
    _require_keys(message, {"type"}, "eos")
    if message["type"] != "eos":
        raise ProtocolError("Expected an 'eos' message.")


def _require_keys(
    message: ControlMessage,
    required: set[str],
    kind: str,
    optional: set[str] | None = None,
) -> None:
    allowed = required | (optional or set())
    missing = required - set(message)
    unknown = set(message) - allowed
    if missing:
        raise ProtocolError(f"'{kind}' message is missing: {sorted(missing)}")
    if unknown:
        raise ProtocolError(f"'{kind}' message has unknown fields: {sorted(unknown)}")


def handshake(
    sample_rate: int,
    *,
    chunk_frames: int,
    hop_length: int,
    prebuffer_chunks: int,
    protocol_version: Literal[1] = 1,
) -> str:
    """Build the required server handshake containing the sample rate."""

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")
    return encode_control(
        {
            "type": "ready",
            "protocol_version": protocol_version,
            "sample_rate": sample_rate,
            "sample_format": "pcm_s16le",
            "channels": 1,
            "chunk_frames": chunk_frames,
            "hop_length": hop_length,
            "chunk_duration_ms": round(chunk_frames * hop_length * 1000 / sample_rate, 3),
            "prebuffer_chunks": prebuffer_chunks,
            "frame_layout": "seq:u32le,is_final:u8,pcm_len:u32le,pcm:i16le[]",
        }
    )
