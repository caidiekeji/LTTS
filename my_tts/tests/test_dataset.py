"""Preprocessing cache, dataset and mixed-batch tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from my_tts.data import (
    AcousticFeatureExtractor,
    DataPreprocessor,
    FeatureConfig,
    TTSDataset,
    TTSRecord,
    collate_tts,
    read_manifest,
    read_prepared_manifest,
    write_prepared_manifest,
)
from my_tts.frontend import BilingualG2P, BilingualTextFrontend, PhonemeVocabulary
from my_tts.interfaces import Language, LanguageSegment
from tests.test_features import sine_wave


def chinese_frontend() -> BilingualTextFrontend:
    symbols = BilingualG2P().convert(
        LanguageSegment("你好", Language.ZH)
    ).phonemes
    return BilingualTextFrontend(PhonemeVocabulary.from_symbols(symbols))


def test_preprocess_cache_dataset_and_manifest(tmp_path: Path) -> None:
    audio_path = tmp_path / "sample.wav"
    alignment_path = tmp_path / "alignment.json"
    sf.write(audio_path, sine_wave(), 24000, subtype="PCM_16")

    extractor = AcousticFeatureExtractor(FeatureConfig())
    frontend = chinese_frontend()
    phoneme_count = len(frontend.process("你好").phoneme_ids)
    frames = extractor.extract_file(audio_path).frames

    # This integral alignment is fixture data for cache mechanics only; it is
    # not used to train or evaluate a model and is not presented as real MFA.
    durations = np.full(phoneme_count, frames // phoneme_count, dtype=np.int64)
    durations[-1] += frames - int(durations.sum())
    alignment_path.write_text(
        json.dumps({"durations": durations.tolist()}),
        encoding="utf-8",
    )
    record = TTSRecord("zh-test", audio_path, "你好", alignment_path, "speaker-a")
    preprocessor = DataPreprocessor(frontend, extractor, tmp_path / "cache")

    prepared = preprocessor.preprocess(record)
    cached_again = preprocessor.preprocess(record)
    assert cached_again.cache_dir == prepared.cache_dir

    dataset = TTSDataset([prepared])
    item = dataset[0]
    assert item["mel"].shape == (frames, 80)
    assert item["phoneme_ids"].shape == (phoneme_count,)
    assert item["language_ids"].tolist() == [Language.ZH] * phoneme_count
    assert int(item["duration"].sum()) == frames

    manifest = tmp_path / "prepared.jsonl"
    write_prepared_manifest([prepared], manifest)
    restored = read_prepared_manifest(manifest)
    assert restored[0].record.utterance_id == "zh-test"
    assert restored[0].cache_dir == prepared.cache_dir


def test_raw_manifest_resolves_relative_paths(tmp_path: Path) -> None:
    manifest = tmp_path / "metadata.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "utterance_id": "sample",
                "audio_path": "audio.wav",
                "text": "你好",
                "alignment_path": "alignment.json",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    record = read_manifest(manifest)[0]
    assert record.audio_path == (tmp_path / "audio.wav").resolve()
    assert record.alignment_path == (tmp_path / "alignment.json").resolve()


def make_batch_item(
    utterance_id: str,
    phoneme_length: int,
    frames: int,
) -> dict:
    durations = torch.zeros(phoneme_length, dtype=torch.long)
    durations[0] = frames
    return {
        "utterance_id": utterance_id,
        "speaker": "test",
        "phoneme_ids": torch.arange(phoneme_length, dtype=torch.long),
        "language_ids": torch.tensor(
            [Language.ZH] if phoneme_length == 1 else [Language.ZH, Language.EN]
        ),
        "duration": durations,
        "mel": torch.ones(frames, 80, dtype=torch.float32),
        "pitch": torch.ones(frames, dtype=torch.float32),
        "energy": torch.ones(frames, dtype=torch.float32),
        "voiced_mask": torch.ones(frames, dtype=torch.bool),
    }


def test_collate_pads_mixed_language_batch_and_masks() -> None:
    batch = collate_tts([
        make_batch_item("short", 1, 4),
        make_batch_item("long", 2, 6),
    ])

    assert batch["phoneme_ids"].shape == (2, 2)
    assert batch["mel"].shape == (2, 6, 80)
    assert batch["phoneme_mask"].tolist() == [[True, False], [True, True]]
    assert batch["mel_mask"].tolist() == [
        [True, True, True, True, False, False],
        [True, True, True, True, True, True],
    ]
    assert batch["phoneme_lengths"].tolist() == [1, 2]
    assert batch["mel_lengths"].tolist() == [4, 6]
