"""Acoustic feature tests using generated sine waves, not training claims."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from my_tts.data.alignment import load_duration_alignment
from my_tts.data.features import AcousticFeatureExtractor, FeatureConfig


def sine_wave(sample_rate: int = 24000, seconds: float = 1.0) -> np.ndarray:
    time = np.arange(int(sample_rate * seconds), dtype=np.float32) / sample_rate
    return (0.2 * np.sin(2 * np.pi * 220.0 * time)).astype(np.float32)


def test_feature_extractor_resamples_and_aligns_all_frames(tmp_path: Path) -> None:
    source = tmp_path / "sine.wav"
    sf.write(source, sine_wave(), 24000, subtype="PCM_16")
    extractor = AcousticFeatureExtractor(FeatureConfig())

    features = extractor.extract_file(source)

    assert features.sample_rate == 22050
    assert features.mel.shape == (87, 80)
    assert features.pitch.shape == (87,)
    assert features.energy.shape == (87,)
    assert features.voiced_mask.shape == (87,)
    assert np.isfinite(features.mel).all()
    assert np.isfinite(features.pitch).all()
    assert np.any(features.voiced_mask)
    assert np.all(features.energy >= 0)


def test_fully_unvoiced_audio_has_finite_zero_pitch() -> None:
    extractor = AcousticFeatureExtractor(FeatureConfig())

    features = extractor.extract_array(np.zeros(22050, dtype=np.float32), 22050)

    assert not features.voiced_mask.any()
    assert np.array_equal(features.pitch, np.zeros(features.frames, dtype=np.float32))


def test_duration_alignment_requires_exact_length_and_sum(tmp_path: Path) -> None:
    path = tmp_path / "alignment.json"
    path.write_text(json.dumps({"durations": [2, 3]}), encoding="utf-8")

    durations = load_duration_alignment(path, phoneme_count=2, mel_frames=5)
    assert durations.tolist() == [2, 3]

    with pytest.raises(ValueError, match="length mismatch"):
        load_duration_alignment(path, phoneme_count=3, mel_frames=5)
    with pytest.raises(ValueError, match="does not equal"):
        load_duration_alignment(path, phoneme_count=2, mel_frames=6)


def test_duration_alignment_rejects_fractional_frames(tmp_path: Path) -> None:
    path = tmp_path / "alignment.json"
    path.write_text(json.dumps({"durations": [1.5, 2]}), encoding="utf-8")

    with pytest.raises(ValueError, match="integer"):
        load_duration_alignment(path, phoneme_count=2, mel_frames=4)
