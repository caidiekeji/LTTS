"""Acoustic feature extraction with explicit frame and dtype contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from my_tts.interfaces import FloatArray


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    sample_rate: int = 22050
    n_mels: int = 80
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    fmin: float = 0.0
    fmax: float = 8000.0
    f0_min: float = 65.0
    f0_max: float = 800.0
    log_floor: float = 1e-5

    def __post_init__(self) -> None:
        positive = (self.sample_rate, self.n_mels, self.n_fft, self.win_length, self.hop_length)
        if any(value <= 0 for value in positive):
            raise ValueError("Audio feature dimensions must be positive.")
        if self.win_length > self.n_fft:
            raise ValueError("win_length cannot exceed n_fft.")
        if not 0 <= self.fmin < self.fmax <= self.sample_rate / 2:
            raise ValueError("Mel frequency range is invalid for the sample rate.")
        if not 0 < self.f0_min < self.f0_max <= self.sample_rate / 2:
            raise ValueError("F0 frequency range is invalid for the sample rate.")
        if not 0 < self.log_floor < 1:
            raise ValueError("log_floor must be between zero and one.")


@dataclass(frozen=True, slots=True)
class FeatureSet:
    """Frame-aligned features; mel shape is ``[frames, n_mels]`` for training."""

    mel: FloatArray
    pitch: FloatArray
    energy: FloatArray
    voiced_mask: np.ndarray
    sample_rate: int

    def __post_init__(self) -> None:
        mel = np.asarray(self.mel, dtype=np.float32)
        pitch = np.asarray(self.pitch, dtype=np.float32)
        energy = np.asarray(self.energy, dtype=np.float32)
        voiced = np.asarray(self.voiced_mask, dtype=bool)
        if mel.ndim != 2 or mel.shape[0] == 0 or mel.shape[1] == 0:
            raise ValueError("Mel features must have non-empty [frames, n_mels] shape.")
        frames = mel.shape[0]
        if pitch.shape != (frames,) or energy.shape != (frames,) or voiced.shape != (frames,):
            raise ValueError("Pitch, energy and voiced mask must align with mel frames.")
        for name, values in (("mel", mel), ("pitch", pitch), ("energy", energy)):
            if not np.isfinite(values).all():
                raise ValueError(f"{name} contains NaN or infinite values.")
        if np.any(pitch < 0) or np.any(energy < 0):
            raise ValueError("Pitch and energy must be non-negative.")
        if self.sample_rate <= 0:
            raise ValueError("Sample rate must be positive.")

        object.__setattr__(self, "mel", mel)
        object.__setattr__(self, "pitch", pitch)
        object.__setattr__(self, "energy", energy)
        object.__setattr__(self, "voiced_mask", voiced)

    @property
    def frames(self) -> int:
        return self.mel.shape[0]


class AcousticFeatureExtractor:
    """Decode, resample and extract log-Mel/F0/RMS features."""

    def __init__(self, config: FeatureConfig = FeatureConfig()) -> None:
        self.config = config

    def extract_file(self, path: str | Path) -> FeatureSet:
        audio_path = Path(path)
        audio, source_rate = sf.read(
            audio_path,
            dtype="float32",
            always_2d=True,
        )
        if audio.shape[0] == 0:
            raise ValueError(f"Audio file is empty: {audio_path}")
        # Averaging channels is deterministic and avoids silently selecting one
        # channel from stereo training data.
        mono = audio.mean(axis=1, dtype=np.float32)
        return self.extract_array(mono, source_rate)

    def extract_array(self, audio: FloatArray, source_rate: int) -> FeatureSet:
        config = self.config
        samples = np.asarray(audio, dtype=np.float32)
        if samples.ndim != 1 or samples.size == 0:
            raise ValueError("Input audio must be a non-empty mono array.")
        if source_rate <= 0:
            raise ValueError("Source sample rate must be positive.")
        if not np.isfinite(samples).all():
            raise ValueError("Input audio contains NaN or infinite values.")

        if source_rate != config.sample_rate:
            divisor = math.gcd(source_rate, config.sample_rate)
            samples = resample_poly(
                samples,
                config.sample_rate // divisor,
                source_rate // divisor,
            ).astype(np.float32)

        mel_power = librosa.feature.melspectrogram(
            y=samples,
            sr=config.sample_rate,
            n_fft=config.n_fft,
            win_length=config.win_length,
            hop_length=config.hop_length,
            window="hann",
            center=True,
            power=2.0,
            n_mels=config.n_mels,
            fmin=config.fmin,
            fmax=config.fmax,
        )
        mel = np.log(np.maximum(mel_power, config.log_floor)).T.astype(np.float32)
        energy = librosa.feature.rms(
            y=samples,
            frame_length=config.win_length,
            hop_length=config.hop_length,
            center=True,
        )[0].astype(np.float32)
        f0, voiced_flag, _ = librosa.pyin(
            samples,
            fmin=config.f0_min,
            fmax=config.f0_max,
            sr=config.sample_rate,
            frame_length=config.win_length,
            hop_length=config.hop_length,
            center=True,
        )
        f0 = np.asarray(f0, dtype=np.float32)
        voiced = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0)
        self._require_same_frames(mel.shape[0], energy, f0, voiced)

        pitch = self._interpolate_unvoiced(f0, voiced)
        return FeatureSet(
            mel=mel,
            pitch=pitch,
            energy=energy,
            voiced_mask=voiced,
            sample_rate=config.sample_rate,
        )

    @staticmethod
    def _interpolate_unvoiced(f0: FloatArray, voiced: np.ndarray) -> FloatArray:
        """Interpolate F0 for unvoiced frames and keep the mask separately."""

        pitch = np.zeros_like(f0, dtype=np.float32)
        if voiced.any():
            indices = np.arange(len(f0))
            pitch = np.interp(indices, indices[voiced], f0[voiced]).astype(np.float32)
        # With no voiced frames, zero is a defined input value; voiced_mask is
        # all false, allowing the acoustic loss to exclude meaningless F0.
        return pitch

    @staticmethod
    def _require_same_frames(frames: int, *arrays: np.ndarray) -> None:
        if any(len(array) != frames for array in arrays):
            shapes = [len(array) for array in arrays]
            raise RuntimeError(
                f"Feature frame mismatch: mel={frames}, other={shapes}. "
                "Check librosa frame_length/hop_length consistency."
            )


def linear_mel(
    audio: FloatArray,
    config: FeatureConfig,
) -> np.ndarray:
    """Power mel spectrogram in ``[frames, n_mels]`` layout, before the log.

    The vocoder's mel reconstruction loss uses this target rather than the log
    version because log compression amplifies tiny errors at low energy, and the
    generator is already trained against log-mel inputs.  Frames follow librosa's
    ``center=True`` grid, matching ``AcousticFeatureExtractor.extract_array``.
    """

    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Linear mel requires a non-empty mono array.")
    mel_power = librosa.feature.melspectrogram(
        y=samples,
        sr=config.sample_rate,
        n_fft=config.n_fft,
        win_length=config.win_length,
        hop_length=config.hop_length,
        window="hann",
        center=True,
        power=2.0,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
    )
    return mel_power.T.astype(np.float32)
