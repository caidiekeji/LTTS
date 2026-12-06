"""Unsupervised phoneme-level forced alignment without external aligners.

Why this module exists
----------------------
FastSpeech2 cannot be trained without a per-phoneme frame duration label, and
the corpus shipped with this project only provides sentence-level text and
audio (no ``.lab`` timings, no external forced aligner available).  Dividing
frames evenly across phonemes would be fabricated supervision, so instead this
module *derives* durations from the audio itself with a monotonic alignment
under a hard constraint that every phoneme receives at least one frame.

Approach
--------
1. Build a per-frame acoustic descriptor from the cached features: log-Mel
   normalised per utterance, plus energy and voicing.  Frames are the same
   frames the acoustic model predicts, so the resulting durations live in the
   model's own frame grid.
2. Insert a ``<lang_switch>``-style boundary as an ordinary phoneme slot; it is
   allowed a short duration because a language switch still occupies time.
3. Run a monotonic dynamic program (Viterbi) over a band around the diagonal.
   The transition cost penalises implausible duration ratios between adjacent
   phonemes rather than penalising absolute length.
4. Emit integer frame counts that sum *exactly* to the mel frame count.  The
   result then passes the same strict validation used by
   :func:`load_duration_alignment`.

What this is and is not
-----------------------
This is *heuristic* supervision, not human-verified or aligner-verified
ground truth.  It is monotonic and frame-exact by construction, but the
phoneme boundaries come from an acoustic proxy.  Any downstream claim about
model quality must say so; this module never pretends to be gold data.
"""

from __future__ import annotations

import numpy as np

from my_tts.interfaces import FloatArray


class AlignmentError(RuntimeError):
    """Raised when no monotonic, frame-exact alignment exists."""


def frame_descriptors(
    mel: FloatArray,
    energy: FloatArray,
    voiced_mask: np.ndarray,
) -> FloatArray:
    """Condense frames into compact descriptors for the alignment cost.

    The descriptor is built from utterance-normalised log-Mel so that a gain
    difference between speakers does not dominate the cost, and it is reduced
    with a fixed orthonormal basis so the cost stays cheap to evaluate.

    Returns an array of shape ``[frames, dim]`` in ``float32``.
    """

    mel = np.asarray(mel, dtype=np.float32)
    energy = np.asarray(energy, dtype=np.float32)
    voiced = np.asarray(voiced_mask, dtype=bool)
    if mel.ndim != 2 or mel.shape[0] == 0:
        raise ValueError("mel must be a non-empty [frames, n_mels] array.")
    frames = mel.shape[0]
    if energy.shape != (frames,) or voiced.shape != (frames,):
        raise ValueError("energy and voiced_mask must align with mel frames.")

    # Per-utterance standardisation: the alignment only needs relative shifts
    # inside one recording, so absolute loudness is irrelevant.
    centred = mel - mel.mean(axis=0, keepdims=True)
    scale = centred.std(axis=0, keepdims=True)
    normalised = centred / np.maximum(scale, 1e-5)

    # Fixed, data-independent reduction.  A random but seeded projection would
    # also work; an index selection is simpler and fully deterministic.
    reduced = normalised[:, ::4]  # 80 -> 20 columns

    e = energy.astype(np.float32)
    e_centred = e - e.mean()
    e_norm = e_centred / max(float(e.std()), 1e-5)
    v = voiced.astype(np.float32)

    descriptor = np.concatenate(
        [reduced, e_norm[:, None], v[:, None]],
        axis=1,
    ).astype(np.float32)
    if not np.isfinite(descriptor).all():
        raise ValueError("Frame descriptors contain non-finite values.")
    return descriptor
