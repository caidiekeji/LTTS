"""Build phoneme-level duration alignments from an external forced aligner.

Why this script does not align by itself
----------------------------------------
FastSpeech2 needs one integer frame count per *phoneme*.  The corpus ships::

    <stem>.lab      character tokens (Chinese characters / English words)
    durations.txt   whole-utterance duration in seconds

Neither is phoneme-level.  Chinese expands non-uniformly: a 14-character line
("夜色从楼群的缝隙里慢慢渗下来") becomes 27 phonemes with this project's G2P, and
that ratio changes per sentence.  Dividing mel frames evenly across phonemes
would therefore produce *fabricated* supervision.  This script refuses to do it
and exits with an explicit error instead of quietly inventing labels.

Workflow
--------
1. ``--check-only`` reports what is missing.  Safe: it never writes anything.
2. Without ``--aligner-cmd`` the script writes the aligner inputs and stops with
   exit code 2, explaining that real alignment is still required.
3. With ``--aligner-cmd`` it runs that command, converts the reported phone
   boundaries into ``{"durations": [...]}``, and re-validates every file through
   :func:`my_tts.data.alignment.load_duration_alignment`.

Exit codes: 0 success, 2 missing prerequisites (normal when no aligner is
installed), 1 invalid output or failed validation.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from my_tts.data.alignment import load_duration_alignment
from my_tts.data.corpus import CorpusRecord, build_corpus
from my_tts.data.features import AcousticFeatureExtractor, FeatureConfig
from my_tts.frontend import BilingualTextFrontend, PhonemeVocabulary
from my_tts.utils.config import load_config

EXIT_INVALID_OUTPUT = 1
EXIT_MISSING_PREREQUISITE = 2


def alignment_path_for(record: CorpusRecord, output_dir: Path) -> Path:
    """Alignment destination; mirrors ``CorpusRecord.alignment_path`` name."""

    return output_dir / f"{record.utterance_id}.alignment.json"


def feature_config_from(config_path: Path) -> FeatureConfig:
    return FeatureConfig(**asdict(load_config(config_path).audio))


def pending_records(
    records: list[CorpusRecord],
    output_dir: Path,
) -> list[CorpusRecord]:
    """Records whose alignment file does not exist yet."""

    return [
        record
        for record in records
        if not alignment_path_for(record, output_dir).is_file()
    ]


def report(records: list[CorpusRecord], output_dir: Path) -> int:
    """Print a factual readiness report and return an exit code."""

    pending = pending_records(records, output_dir)
    languages: dict[str, int] = {}
    for record in records:
        name = record.language.name
        languages[name] = languages.get(name, 0) + 1
    print(f"records           : {len(records)}")
    print(f"by language       : {languages}")
    print(f"alignment present : {len(records) - len(pending)}")
    print(f"alignment missing : {len(pending)}")
    if pending:
        print("")
        print("Phoneme alignment cannot be derived from the shipped corpus.")
        print(f"Expected one file per utterance: {alignment_path_for(pending[0], output_dir)}")
        print('Schema: {"durations": [int, ...]} summing to the mel frame count.')
        print("Provide --aligner-cmd once a forced aligner is available.")
        return EXIT_MISSING_PREREQUISITE
    return 0


def write_aligner_inputs(
    records: list[CorpusRecord],
    *,
    frontend: BilingualTextFrontend,
    directory: Path,
) -> dict[str, list[str]]:
    """Emit phoneme sequences an external aligner can consume.

    Returns ``{utterance_id: phonemes}`` so boundary conversion can verify the
    aligner saw exactly the symbol sequence the frontend produces.
    """

    directory.mkdir(parents=True, exist_ok=True)
    sequences: dict[str, list[str]] = {}
    with (directory / "phonemes.txt").open("w", encoding="utf-8") as handle:
        for record in records:
            output = frontend.process(record.text)
            phonemes = list(output.phonemes)
            sequences[record.utterance_id] = phonemes
            handle.write(f"{record.utterance_id}\t{' '.join(phonemes)}\n")
    return sequences


def parse_aligner_output(aligner_output: Path) -> dict[str, list[tuple[str, float, float]]]:
    """Parse aligner JSONL into ``{utt_id: [(symbol, start_s, end_s), ...]}``."""

    parsed: dict[str, list[tuple[str, float, float]]] = {}
    with aligner_output.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if not isinstance(raw, dict) or "utt_id" not in raw or "phones" not in raw:
                raise ValueError(
                    f"{aligner_output.name}:{line_number} requires utt_id and phones."
                )
            utterance_id = str(raw["utt_id"])
            if utterance_id in parsed:
                raise ValueError(
                    f"{aligner_output.name}:{line_number} repeats {utterance_id!r}."
                )
            phones: list[tuple[str, float, float]] = []
            for entry in raw["phones"]:
                symbol, start, end = entry
                start, end = float(start), float(end)
                if end < start:
                    raise ValueError(
                        f"{utterance_id}: phone {symbol!r} ends before it starts."
                    )
                phones.append((str(symbol), start, end))
            parsed[utterance_id] = phones
    if not parsed:
        raise ValueError("Aligner output contains no alignments.")
    return parsed


def durations_from_boundaries(
    phones: list[tuple[str, float, float]],
    *,
    sample_rate: int,
    hop_length: int,
    mel_frames: int,
) -> list[int]:
    """Convert timed phone boundaries to frame counts summing to ``mel_frames``.

    Each boundary is snapped to the nearest frame edge.  The final phone absorbs
    the cumulative rounding residual so the frame sum is exact rather than
    drifting by a frame or two per utterance.
    """

    frames: list[int] = []
    for _symbol, start, end in phones:
        begin = int(round(start * sample_rate / hop_length))
        finish = int(round(end * sample_rate / hop_length))
        frames.append(finish - begin)
    residual = mel_frames - sum(frames)
    if frames:
        frames[-1] += residual
    if any(value < 0 for value in frames):
        raise ValueError(
            "Rounding produced a negative phone duration; check aligner boundaries."
        )
    return frames


def write_alignments(
    *,
    sequences: dict[str, list[str]],
    parsed: dict[str, list[tuple[str, float, float]]],
    mel_frames: dict[str, int],
    output_dir: Path,
    sample_rate: int,
    hop_length: int,
) -> list[Path]:
    """Validate and write one alignment file per utterance."""

    written: list[Path] = []
    for utterance_id, expected in sequences.items():
        phones = parsed.get(utterance_id)
        if phones is None:
            raise ValueError(f"Aligner output is missing {utterance_id!r}.")
        if len(phones) != len(expected):
            raise ValueError(
                f"{utterance_id}: aligner returned {len(phones)} phones but the "
                f"frontend produced {len(expected)}."
            )
        mismatched = [
            (index, symbol, wanted)
            for index, ((symbol, _start, _end), wanted) in enumerate(
                zip(phones, expected)
            )
            if symbol != wanted
        ]
        if mismatched:
            index, symbol, wanted = mismatched[0]
            raise ValueError(
                f"{utterance_id}: aligner phone {index} is {symbol!r} but the "
                f"frontend produced {wanted!r}."
            )
        target = mel_frames[utterance_id]
        durations = durations_from_boundaries(
            phones,
            sample_rate=sample_rate,
            hop_length=hop_length,
            mel_frames=target,
        )
        # Record the symbol of every duration so training can verify the aligner
        # saw exactly the frontend sequence, not merely the same number of phones.
        payload = {"durations": durations, "phonemes": list(expected)}

        # Validate with the identical contract training will apply.
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as handle:
            json.dump(payload, handle)
            temporary = Path(handle.name)
        try:
            load_duration_alignment(
                temporary,
                phoneme_count=len(expected),
                mel_frames=target,
                phonemes=expected,
            )
        finally:
            temporary.unlink(missing_ok=True)

        destination = output_dir / f"{utterance_id}.alignment.json"
        destination.write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )
        written.append(destination)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True, help="train.list path.")
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--durations", type=Path, default=None)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True, help="phoneme2id.json.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--aligner-cmd",
        default=None,
        help="Command template run after writing inputs; {input_dir} and "
        "{output_file} are substituted. Omit to write inputs only.",
    )
    args = parser.parse_args(argv)

    records = build_corpus(
        args.list,
        metadata_csv=args.metadata_csv,
        durations_path=args.durations,
    )
    if args.check_only:
        return report(records, args.output_dir)

    pending = pending_records(records, args.output_dir)
    if not pending:
        print("All records already have alignments; nothing to do.")
        return 0

    frontend = BilingualTextFrontend(PhonemeVocabulary.load(args.vocab))
    sequences = write_aligner_inputs(
        pending,
        frontend=frontend,
        directory=args.output_dir / "aligner_inputs",
    )
    print(f"Wrote aligner inputs for {len(pending)} records.")

    if not args.aligner_cmd:
        print("")
        print("No --aligner-cmd given, so no alignment was produced.")
        print("Phoneme durations require real forced alignment; this script never")
        print("fabricates them by dividing mel frames evenly.")
        return EXIT_MISSING_PREREQUISITE

    config = feature_config_from(args.config)
    extractor = AcousticFeatureExtractor(config)
    mel_frames = {
        record.utterance_id: extractor.extract_file(record.audio_path).frames
        for record in pending
    }

    aligner_output = args.output_dir / "alignment.jsonl"
    command = args.aligner_cmd.format(
        input_dir=shlex.quote(str(args.output_dir / "aligner_inputs")),
        output_file=shlex.quote(str(aligner_output)),
    )
    completed = subprocess.run(command, shell=True, check=False)
    if completed.returncode != 0:
        print(f"Aligner exited with {completed.returncode}.", file=sys.stderr)
        return EXIT_INVALID_OUTPUT
    if not aligner_output.is_file():
        print(f"Aligner did not create {aligner_output}.", file=sys.stderr)
        return EXIT_INVALID_OUTPUT

    try:
        parsed = parse_aligner_output(aligner_output)
        written = write_alignments(
            sequences=sequences,
            parsed=parsed,
            mel_frames=mel_frames,
            output_dir=args.output_dir,
            sample_rate=config.sample_rate,
            hop_length=config.hop_length,
        )
    except (ValueError, KeyError) as error:
        print(f"Alignment validation failed: {error}", file=sys.stderr)
        return EXIT_INVALID_OUTPUT
    print(f"Wrote {len(written)} validated alignment files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
