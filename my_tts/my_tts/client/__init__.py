"""Streaming TTS client: wire decoding, jitter buffering and playback.

The client mirrors the server contracts instead of importing server modules:
``protocol`` and ``jitter`` depend on nothing beyond the standard library and
NumPy, so the playback side can be installed without the model stack.
"""

from my_tts.client.jitter import JitterBuffer, JitterStats, PCM16Frame
from my_tts.client.protocol import (
    ClientProtocolError,
    HandshakeInfo,
    ServerEnd,
    ServerError,
    decode_binary_frame,
    parse_server_message,
)
from my_tts.client.sinks import (
    AudioSink,
    NullSink,
    SoundDeviceSink,
    WavFileSink,
    create_sink,
)
from my_tts.client.streaming import StreamResult, StreamingTTSClient, synthesize_to_wav

__all__ = [
    "AudioSink",
    "ClientProtocolError",
    "HandshakeInfo",
    "JitterBuffer",
    "JitterStats",
    "NullSink",
    "PCM16Frame",
    "ServerEnd",
    "ServerError",
    "SoundDeviceSink",
    "StreamResult",
    "StreamingTTSClient",
    "WavFileSink",
    "create_sink",
    "decode_binary_frame",
    "parse_server_message",
    "synthesize_to_wav",
]
