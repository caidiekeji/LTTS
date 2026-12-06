"""Client-side decoding of the server wire protocol.

The server's ``my_tts.service.protocol`` module is the authority; this module
re-implements only the parts a client must understand.  Duplicating ~80 lines of
framing is intentional: the client is installed alongside the audio stack, not
the PyTorch stack, and a shared module would drag the service dependencies in.

Decoding is strict for the same reason it is on the server: a frame whose
declared length disagrees with its payload is a framing bug, and "skipping the
bad bytes" turns it into silent audio corruption instead of a visible error.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from typing import Any, Literal, Mapping, TypeAlias

HEADER = struct.Struct("<IBI")
HEADER_SIZE = HEADER.size
MAX_PCM_BYTES = 1 << 20
MAX_TEXT_BYTES = 64 * 1024

#: Only protocol version 1 exists; a client must refuse an unknown revision
#: rather than guess the meaning of fields it was not written against.
SUPPORTED_PROTOCOL_VERSIONS: frozenset[int] = frozenset({1})

#: The single sample format the protocol can describe today.
SAMPLE_FORMAT_PCM16LE = "pcm_s16le"


class ClientProtocolError(RuntimeError):
    """Raised for malformed server frames, control messages or handshakes."""


@dataclass(frozen=True, slots=True)
class HandshakeInfo:
    """Server greeting; every value here changes how audio must be decoded."""

    protocol_version: int
    sample_rate: int
    sample_format: str
    channels: int
    chunk_frames: int
    hop_length: int
    chunk_duration_ms: float
    prebuffer_chunks: int
    frame_layout: str

    @property
    def bytes_per_chunk(self) -> int:
        """Exact PCM16 size of one full audio chunk, derived from the contract."""

        return self.chunk_frames * self.hop_length * 2 * self.channels

    @property
    def chunk_duration_seconds(self) -> float:
        return self.chunk_duration_ms / 1000.0


@dataclass(frozen=True, slots=True)
class ServerError:
    """``{"type": "error"}`` control message."""

    code: str
    message: str


@dataclass(frozen=True, slots=True)
class ServerEnd:
    """``{"type": "end"}`` control message carrying server-side measurements."""

    first_packet_ms: float | None
    completed_ms: float | None
    chunk_count: int
    cancelled: bool
    error: str | None


@dataclass(frozen=True, slots=True)
class ServerStart:
    """``{"type": "start"}`` control message naming the accepted request."""

    request_id: str


ServerMessage: TypeAlias = HandshakeInfo | ServerStart | ServerEnd | ServerError


def decode_binary_frame(data: bytes) -> tuple[int, bool, bytes]:
    """Decode one audio frame into ``(seq, is_final, pcm)``."""

    if len(data) < HEADER_SIZE:
        raise ClientProtocolError("Binary frame is shorter than its header.")
    seq, is_final, pcm_len = HEADER.unpack_from(data)
    if is_final not in (0, 1):
        raise ClientProtocolError("is_final must be 0 or 1.")
    if pcm_len > MAX_PCM_BYTES:
        raise ClientProtocolError("Declared PCM length exceeds the frame size limit.")
    if is_final and pcm_len:
        raise ClientProtocolError("A final frame must have an empty PCM payload.")
    if len(data) != HEADER_SIZE + pcm_len:
        raise ClientProtocolError(
            f"Frame declares {pcm_len} PCM bytes but carries {len(data) - HEADER_SIZE}."
        )
    return seq, bool(is_final), data[HEADER_SIZE:]


def parse_server_message(data: bytes | str) -> ServerMessage:
    """Parse one control message and validate its fields by type."""

    if isinstance(data, bytes):
        if len(data) > MAX_TEXT_BYTES:
            raise ClientProtocolError("Control message exceeds the size limit.")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ClientProtocolError("Control message is not valid UTF-8.") from error
    else:
        text = data
        if len(text) > MAX_TEXT_BYTES:
            raise ClientProtocolError("Control message exceeds the size limit.")
    try:
        message = json.loads(text)
    except json.JSONDecodeError as error:
        raise ClientProtocolError("Control message is not valid JSON.") from error
    if not isinstance(message, dict):
        raise ClientProtocolError("Control message must be a JSON object.")

    message_type = message.get("type")
    if message_type == "ready":
        return _parse_handshake(message)
    if message_type == "start":
        return ServerStart(request_id=_require_str(message, "request_id"))
    if message_type == "end":
        return _parse_end(message)
    if message_type == "error":
        return _parse_error(message)
    if message_type == "cancelled":
        # Cancellation is reported on the control channel only; the transport
        # layer turns it into a distinct outcome, not into a server error.
        return ServerError(code="cancelled", message="Request was cancelled.")
    raise ClientProtocolError(f"Unsupported control message type: {message_type!r}")


def _parse_handshake(message: Mapping[str, Any]) -> HandshakeInfo:
    version = _require_int(message, "protocol_version")
    if version not in SUPPORTED_PROTOCOL_VERSIONS:
        raise ClientProtocolError(
            f"Server protocol version {version} is not supported; "
            f"this client speaks {sorted(SUPPORTED_PROTOCOL_VERSIONS)}."
        )
    sample_rate = _require_int(message, "sample_rate")
    if sample_rate <= 0:
        raise ClientProtocolError("Handshake sample_rate must be positive.")
    sample_format = _require_str(message, "sample_format")
    # The whole client is PCM16; pretending to play another format would emit
    # noise at full volume rather than an error.
    if sample_format != SAMPLE_FORMAT_PCM16LE:
        raise ClientProtocolError(
            f"Unsupported sample_format {sample_format!r}; expected {SAMPLE_FORMAT_PCM16LE!r}."
        )
    channels = _require_int(message, "channels")
    if channels != 1:
        raise ClientProtocolError("Only mono streams are supported.")
    chunk_frames = _require_int(message, "chunk_frames")
    hop_length = _require_int(message, "hop_length")
    if chunk_frames <= 0 or hop_length <= 0:
        raise ClientProtocolError("chunk_frames and hop_length must be positive.")
    prebuffer = _require_int(message, "prebuffer_chunks")
    if prebuffer < 0:
        raise ClientProtocolError("prebuffer_chunks cannot be negative.")
    duration = message.get("chunk_duration_ms")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ClientProtocolError("Handshake requires a numeric chunk_duration_ms.")
    if not math.isfinite(float(duration)) or float(duration) <= 0.0:
        raise ClientProtocolError("chunk_duration_ms must be finite and positive.")
    expected_ms = chunk_frames * hop_length * 1000.0 / sample_rate
    if abs(float(duration) - expected_ms) > max(1.0, 0.01 * expected_ms):
        # A mismatch means the server is describing a different slicing than the
        # one it will send; prebuffering decisions would then be wrong.
        raise ClientProtocolError(
            f"chunk_duration_ms={duration} disagrees with chunk_frames*hop_length/"
            f"sample_rate={expected_ms:.3f}."
        )
    return HandshakeInfo(
        protocol_version=version,
        sample_rate=sample_rate,
        sample_format=sample_format,
        channels=channels,
        chunk_frames=chunk_frames,
        hop_length=hop_length,
        chunk_duration_ms=float(duration),
        prebuffer_chunks=prebuffer,
        frame_layout=_require_str(message, "frame_layout"),
    )


def _parse_end(message: Mapping[str, Any]) -> ServerEnd:
    return ServerEnd(
        first_packet_ms=_optional_float(message, "first_packet_ms"),
        completed_ms=_optional_float(message, "completed_ms"),
        chunk_count=_require_int(message, "chunk_count"),
        cancelled=_require_bool(message, "cancelled"),
        error=_optional_str(message, "error"),
    )


def _parse_error(message: Mapping[str, Any]) -> ServerError:
    return ServerError(
        code=_require_str(message, "code"),
        message=_require_str(message, "message"),
    )


def _require_int(message: Mapping[str, Any], key: str) -> int:
    value = message.get(key)
    # ``bool`` is an ``int`` subclass; accepting it would let ``true`` pass as 1.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ClientProtocolError(f"Field {key!r} must be an integer.")
    return value


def _require_bool(message: Mapping[str, Any], key: str) -> bool:
    value = message.get(key)
    if not isinstance(value, bool):
        raise ClientProtocolError(f"Field {key!r} must be a boolean.")
    return value


def _require_str(message: Mapping[str, Any], key: str) -> str:
    value = message.get(key)
    if not isinstance(value, str) or not value:
        raise ClientProtocolError(f"Field {key!r} must be a non-empty string.")
    return value


def _optional_str(message: Mapping[str, Any], key: str) -> str | None:
    value = message.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ClientProtocolError(f"Field {key!r} must be a string or null.")
    return value


def _optional_float(message: Mapping[str, Any], key: str) -> float | None:
    value = message.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ClientProtocolError(f"Field {key!r} must be numeric or null.")
    if not math.isfinite(float(value)):
        raise ClientProtocolError(f"Field {key!r} must be finite.")
    return float(value)


def build_request(text: str) -> str:
    """Serialize a ``tts`` request message."""

    return json.dumps({"type": "tts", "text": text}, ensure_ascii=False)


def build_cancel(request_id: str | None = None) -> str:
    payload: dict[str, Any] = {"type": "cancel"}
    if request_id is not None:
        payload["request_id"] = request_id
    return json.dumps(payload)


#: Literal alias kept for callers that annotate outcomes explicitly.
Outcome = Literal["completed", "cancelled", "failed"]
