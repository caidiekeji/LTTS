"""Export checkpoints to ONNX and verify numeric parity with PyTorch."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from my_tts.export.onnx import export_acoustic, export_vocoder
from my_tts.runtime import load_acoustic_checkpoint, load_vocoder_checkpoint

#: Trigram graphs are expected to match closely; float rounding in ONNX kernels
#: (different summation order) shows up at 1e-4 for fp32, so this gate is tight
#: enough to catch a wrong graph while tolerating kernel differences.
DEFAULT_TOLERANCE = 1e-3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acoustic-checkpoint", type=Path, default=None)
    parser.add_argument("--vocoder-checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=512,
        help=(
            "Mel frames the exported acoustic graph always emits. Pick it from "
            "the longest utterance the deployment must serve: shorter texts are "
            "zero-padded (and masked), longer ones are truncated."
        ),
    )
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.acoustic_checkpoint is None and args.vocoder_checkpoint is None:
        parser.error("At least one checkpoint must be provided.")

    reports = []
    try:
        if args.acoustic_checkpoint is not None:
            model, _ = load_acoustic_checkpoint(args.acoustic_checkpoint)
            reports.append(
                export_acoustic(
                    model,
                    args.output_dir / "acoustic.onnx",
                    sequence_length=args.sequence_length,
                    max_frames=args.max_frames,
                )
            )
        if args.vocoder_checkpoint is not None:
            vocoder, _ = load_vocoder_checkpoint(args.vocoder_checkpoint)
            reports.append(
                export_vocoder(
                    vocoder.generator,
                    args.output_dir / "vocoder.onnx",
                    frames=args.frames,
                )
            )
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        logging.error("Export failed: %s", error)
        return 2

    failed = False
    for report in reports:
        verdict = "ok" if report.max_abs_error <= args.tolerance else "MISMATCH"
        logging.info(
            "%s -> %s (%s, max_abs_error=%.3e)",
            report.kind,
            report.path,
            verdict,
            report.max_abs_error,
        )
        failed = failed or report.max_abs_error > args.tolerance

    if args.json:
        print(json.dumps([report.to_dict() for report in reports], indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
