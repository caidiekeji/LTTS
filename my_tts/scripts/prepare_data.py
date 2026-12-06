"""Preprocess JSONL metadata into validated, cached FastSpeech2 features."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from my_tts.data.dataset import (
    DataPreprocessor,
    read_manifest,
    write_prepared_manifest,
)
from my_tts.data.features import AcousticFeatureExtractor, FeatureConfig
from my_tts.frontend import BilingualTextFrontend, PhonemeVocabulary
from my_tts.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="Raw input JSONL.")
    parser.add_argument("--vocab", type=Path, required=True, help="phoneme2id.json.")
    parser.add_argument("--config", type=Path, required=True, help="YAML configuration.")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Prepared output JSONL.")
    args = parser.parse_args()

    app_config = load_config(args.config)
    feature_config = FeatureConfig(**asdict(app_config.audio))
    frontend = BilingualTextFrontend(PhonemeVocabulary.load(args.vocab))
    preprocessor = DataPreprocessor(
        frontend=frontend,
        feature_extractor=AcousticFeatureExtractor(feature_config),
        cache_root=args.cache_dir,
    )

    records = read_manifest(args.metadata)
    prepared = []
    for index, record in enumerate(records, start=1):
        prepared.append(preprocessor.preprocess(record))
        print(f"[{index}/{len(records)}] {record.utterance_id}", flush=True)
    write_prepared_manifest(prepared, args.output)
    print(f"Prepared {len(prepared)} samples: {args.output}")


if __name__ == "__main__":
    main()
