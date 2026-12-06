"""Tests for strict YAML parsing and configuration validation."""

from pathlib import Path

import pytest

from my_tts.utils.config import load_config


def test_load_default_config() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "default.yaml"

    config = load_config(config_path)

    assert config.audio.sample_rate == 22050
    assert config.audio.n_mels == 80
    assert config.streaming.prebuffer_chunks == 2


def test_unknown_config_key_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text("audio:\n  sample_rat: 22050\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sample_rat"):
        load_config(config_path)


def test_invalid_overlap_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(
        "streaming:\n  chunk_frames: 20\n  overlap_frames: 20\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="overlap_frames"):
        load_config(config_path)
