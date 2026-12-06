"""Forced-alignment duration loading and integrity checks."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def load_duration_alignment(
    path: str | Path,
    *,
    phoneme_count: int,
    mel_frames: int,
    phonemes: Sequence[str] | None = None,
) -> np.ndarray:
    """Load integer durations produced by an external forced aligner.

    Expected JSON schema: ``{"durations": [1, 3, ...]}``, optionally with a
    ``"phonemes"`` array recording which symbol each duration belongs to.  When
    both the expected ``phonemes`` and the recorded sequence are present they
    must match exactly: equal counts alone would let a misordered alignment pass
    and teach the model a wrong phoneme/frame pairing.

    Durations must be positive for every phoneme.  The acoustic model rejects
    zero-length valid phonemes (they have no frame to predict), so accepting a
    zero here would only move the failure into training after a full
    preprocessing pass.
    """

    if phoneme_count <= 0 or mel_frames <= 0:
        raise ValueError("Phoneme count and mel frames must be positive.")
    alignment_path = Path(path)
    with alignment_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or not set(raw) <= {"durations", "phonemes"}:
        raise ValueError(
            "Alignment JSON may only contain 'durations' and optional 'phonemes'."
        )
    if "durations" not in raw:
        raise ValueError("Alignment JSON must contain a 'durations' field.")
    values = raw["durations"]
    if not isinstance(values, list):
        raise ValueError("Alignment durations must be a JSON array.")
    if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
        raise ValueError("Every duration must be an integer number of mel frames.")

    durations = np.asarray(values, dtype=np.int64)
    if durations.ndim != 1 or len(durations) != phoneme_count:
        raise ValueError(
            f"Duration/phoneme length mismatch: {len(durations)} vs {phoneme_count}."
        )
    if np.any(durations <= 0):
        raise ValueError("Every phoneme needs a positive duration.")
    if int(durations.sum()) != mel_frames:
        raise ValueError(
            f"Duration sum ({int(durations.sum())}) does not equal mel frames "
            f"({mel_frames}) for {alignment_path}."
        )

    recorded = raw.get("phonemes")
    if recorded is not None:
        if not isinstance(recorded, list) or any(
            not isinstance(symbol, str) for symbol in recorded
        ):
            raise ValueError("Alignment 'phonemes' must be an array of strings.")
        if phonemes is not None and list(recorded) != list(phonemes):
            raise ValueError(
                f"Alignment phonemes do not match the frontend sequence for "
                f"{alignment_path}."
            )
    return durations
