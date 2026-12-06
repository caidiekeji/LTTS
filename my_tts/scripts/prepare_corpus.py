"""Preprocess a corpus export into cached FastSpeech2 features.

Two modes, chosen automatically per utterance
---------------------------------------------
* **alignment present** — ``<stem>.alignment.json`` exists, so durations are
  validated and cached, and the sample is marked trainable.
* **alignment missing** — mel/F0/energy/voiced-mask are still extracted (they do
  not depend on labels), but no duration is written and the sample is marked
  ``pending_alignment``.

No duration is ever inferred here.  Mel-only caches are useful for verifying
decoding, resampling, frame contracts and I/O throughput on real audio; they are
*not* training-ready and the script reports them separately.

Outputs
-------
``<cache-dir>/<key>/{mel,pitch,energy,voiced_mask,phoneme_ids,language_ids}.npy``
plus ``metadata.json`` and, only when aligned, ``duration.npy``.

The prepared manifest is JSONL with one record per utterance and an explicit
``status`` field so downstream training can refuse unaligned samples instead of
silently training on a partial dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from my_tts.data.alignment import load_duration_alignment
from my_tts.data.corpus import CorpusRecord, build_corpus
from my_tts.data.dataset import STATUS_PENDING, STATUS_TRAINABLE
from my_tts.data.features import AcousticFeatureExtractor, FeatureConfig
from my_tts.frontend import BilingualTextFrontend, PhonemeVocabulary
from my_tts.utils.config import load_config

# Cache payload actually written; ``duration.npy`` is conditional.
_BASE_FILES = (
    "mel.npy",
    "pitch.npy",
    "energy.npy",
    "voiced_mask.npy",
    "phoneme_ids.npy",
    "language_ids.npy",
)


def _fingerprint(
    record: CorpusRecord,
    feature_config: FeatureConfig,
    vocabulary: PhonemeVocabulary,
    *,
    align: bool,
) -> str:
    """Content-addressed cache key; alignment presence is part of the identity.

    Including ``align`` prevents a mel-only cache from being mistaken for a
    complete one after alignment files arrive.
    """

    audio_stat = record.audio_path.stat()
    payload: dict[str, Any] = {
        "utterance_id": record.utterance_id,
        "audio_path": str(record.audio_path.resolve()),
        "audio_size": audio_stat.st_size,
        "audio_mtime_ns": audio_stat.st_mtime_ns,
        "text": record.text,
        "features": asdict(feature_config),
        "vocabulary": dict(sorted(vocabulary.phoneme2id.items())),
        "aligned": align,
    }
    if align:
        align_stat = record.alignment_path.stat()
        payload["alignment_size"] = align_stat.st_size
        payload["alignment_mtime_ns"] = align_stat.st_mtime_ns
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cache_is_valid(cache_dir: Path, fingerprint: str, *, align: bool) -> bool:
    required = _BASE_FILES + (("duration.npy",) if align else ())
    if not all((cache_dir / name).is_file() for name in required):
        return False
    metadata_path = cache_dir / "metadata.json"
    if not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return metadata.get("fingerprint") == fingerprint


def preprocess_one(
    record: CorpusRecord,
    *,
    frontend: BilingualTextFrontend,
    extractor: AcousticFeatureExtractor,
    vocabulary: PhonemeVocabulary,
    cache_root: Path,
) -> dict[str, Any]:
    """Extract and cache one utterance; returns its manifest entry."""

    align = record.alignment_path.is_file()
    fingerprint = _fingerprint(
        record, extractor.config, vocabulary, align=align
    )
    cache_key = hashlib.sha256(
        f"{record.utterance_id}\0{fingerprint}".encode("utf-8")
    ).hexdigest()[:24]
    cache_dir = cache_root / cache_key
    status = STATUS_TRAINABLE if align else STATUS_PENDING

    entry: dict[str, Any] = {
        "utterance_id": record.utterance_id,
        "audio_path": str(record.audio_path),
        "text": record.text,
        "speaker": record.speaker,
        "language": record.language.name,
        "alignment_path": str(record.alignment_path),
        "cache_dir": str(cache_dir),
        "status": status,
    }

    if _cache_is_valid(cache_dir, fingerprint, align=align):
        entry["cached"] = True
        metadata = json.loads((cache_dir / "metadata.json").read_text(encoding="utf-8"))
        entry["frames"] = metadata["frames"]
        return entry

    started = time.perf_counter()
    frontend_output = frontend.process(record.text)
    features = extractor.extract_file(record.audio_path)

    arrays: dict[str, np.ndarray] = {
        "mel.npy": features.mel,
        "pitch.npy": features.pitch,
        "energy.npy": features.energy,
        "voiced_mask.npy": features.voiced_mask,
        "phoneme_ids.npy": frontend_output.phoneme_ids,
        "language_ids.npy": frontend_output.language_ids,
    }
    if align:
        # Only a real aligner output is accepted; the loader enforces phoneme
        # count, phoneme identity and an exact mel-frame sum.
        arrays["duration.npy"] = load_duration_alignment(
            record.alignment_path,
            phoneme_count=len(frontend_output.phoneme_ids),
            mel_frames=features.frames,
            phonemes=frontend_output.phonemes,
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    for filename, array in arrays.items():
        np.save(cache_dir / filename, np.asarray(array), allow_pickle=False)

    metadata = {
        "utterance_id": record.utterance_id,
        "fingerprint": fingerprint,
        "status": status,
        "frames": features.frames,
        "phonemes": int(len(frontend_output.phoneme_ids)),
        "duration_seconds": round(features.frames * extractor.config.hop_length
                                  / extractor.config.sample_rate, 3),
        "feature_config": asdict(extractor.config),
    }
    # Written last: it is the completion marker for this cache directory.
    (cache_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    entry["cached"] = False
    entry["frames"] = features.frames
    entry["phonemes"] = metadata["phonemes"]
    entry["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True, help="train.list path.")
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--durations", type=Path, default=None)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True, help="phoneme2id.json.")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Prepared JSONL.")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most N records (0 = all); useful for a quick smoke run.",
    )
    parser.add_argument(
        "--require-all-aligned",
        action="store_true",
        help="Exit non-zero if any record lacks alignment.",
    )
    args = parser.parse_args(argv)

    records = build_corpus(
        args.list,
        metadata_csv=args.metadata_csv,
        durations_path=args.durations,
    )
    if args.limit:
        records = records[: args.limit]

    config = FeatureConfig(**asdict(load_config(args.config).audio))
    vocabulary = PhonemeVocabulary.load(args.vocab)
    frontend = BilingualTextFrontend(vocabulary)
    extractor = AcousticFeatureExtractor(config)

    entries: list[dict[str, Any]] = []
    trainable = 0
    started = time.perf_counter()
    total_new = 0
    for index, record in enumerate(records, start=1):
        entry = preprocess_one(
            record,
            frontend=frontend,
            extractor=extractor,
            vocabulary=vocabulary,
            cache_root=args.cache_dir,
        )
        entries.append(entry)
        if entry["status"] == STATUS_TRAINABLE:
            trainable += 1
        if not entry.get("cached"):
            total_new += 1
        print(
            f"[{index}/{len(records)}] {record.utterance_id} "
            f"frames={entry['frames']} status={entry['status']}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    temporary.replace(args.output)

    elapsed = time.perf_counter() - started
    total_frames = sum(int(entry["frames"]) for entry in entries)
    audio_seconds = total_frames * config.hop_length / config.sample_rate
    print("")
    print(f"records      : {len(entries)}")
    print(f"trainable    : {trainable}")
    print(f"pending      : {len(entries) - trainable}")
    print(f"newly cached : {total_new}")
    print(f"audio total  : {audio_seconds / 60:.2f} min")
    print(f"wall time    : {elapsed:.2f} s")
    if elapsed > 0 and total_new:
        # Throughput of preprocessing only; says nothing about synthesis speed.
        print(f"prep RTF     : {elapsed / audio_seconds:.4f} x realtime")
    print(f"manifest     : {args.output}")

    if args.require_all_aligned and trainable != len(entries):
        print(
            f"{len(entries) - trainable} record(s) lack alignment; refusing to "
            "report a trainable dataset.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
