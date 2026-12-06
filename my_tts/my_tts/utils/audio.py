"""Audio validation and wire-format conversion utilities."""

from __future__ import annotations

import numpy as np

from my_tts.interfaces import FloatArray


def validate_mel(mel_spectrogram: FloatArray) -> FloatArray:
    """Validate the public acoustic/vocoder boundary without hiding bad data."""

    mel = np.asarray(mel_spectrogram, dtype=np.float32)
    if mel.ndim != 2:
        raise ValueError("Mel spectrogram must have shape [n_mels, frames].")
    if mel.shape[0] == 0 or mel.shape[1] == 0:
        raise ValueError("Mel spectrogram cannot have an empty dimension.")
    if not np.isfinite(mel).all():
        raise ValueError("Mel spectrogram contains NaN or infinite values.")
    return mel


def validate_waveform(waveform: FloatArray) -> FloatArray:
    """Require one-channel float32 PCM and reject non-finite model output."""

    audio = np.asarray(waveform, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Waveform must be a one-dimensional mono array.")
    if not np.isfinite(audio).all():
        raise ValueError("Waveform contains NaN or infinite values.")
    return audio


def float_to_pcm16(waveform: FloatArray) -> bytes:
    """Convert normalized float PCM to signed little-endian PCM16.

    Positive and negative full-scale values use their respective integer
    endpoints (32767 and -32768).  Values outside [-1, 1] are clipped rather
    than wrapped, preventing overflow clicks at the streaming boundary.
    """

    audio = validate_waveform(waveform)
    clipped = np.clip(audio, -1.0, 1.0)
    scaled = np.where(clipped >= 0.0, clipped * 32767.0, clipped * 32768.0)
    return np.rint(scaled).astype("<i2", copy=False).tobytes()
