"""Validation metrics with explicit, non-overclaiming definitions."""

from __future__ import annotations

import numpy as np
import torch

from my_tts.interfaces import FloatArray


def mel_mcd(predicted: FloatArray, target: FloatArray) -> float:
    """Approximate mel cepstral distortion in dB from log-Mel frames.

    Standard MCD requires MFCCs computed with a DCT over a Mel filterbank and
    per-utterance mean normalization.  Here a DCT is applied directly to
    ``[frames, n_mels]`` log-Mel features, so the score is a **Mel-MCD
    approximation** and is only comparable to scores produced the same way.
    Callers must label it as such in reports.
    """

    pred = np.asarray(predicted, dtype=np.float64)
    ref = np.asarray(target, dtype=np.float64)
    if pred.ndim != 2 or ref.ndim != 2 or pred.shape[0] != ref.shape[0]:
        raise ValueError("MCD inputs must share [frames, n_mels] and frame count.")
    frames = min(pred.shape[0], ref.shape[0])
    # Drop C0, which mainly carries frame energy, as is conventional for MCD.
    cep_pred = cepstral(pred[:frames])[:, 1:]
    cep_ref = cepstral(ref[:frames])[:, 1:]
    difference = cep_pred - cep_ref
    distance = np.sqrt(2.0 * np.sum(difference**2, axis=1))
    return float(np.mean(distance) * (10.0 / np.log(10.0)))


def cepstral(log_mel: FloatArray) -> np.ndarray:
    """Orthonormal DCT-II over the mel axis, equivalent to a mel-cepstrum."""

    from scipy.fft import dct

    return dct(log_mel, type=2, axis=1, norm="ortho")


def f0_rmse(
    predicted: FloatArray,
    target: FloatArray,
    voiced_mask: np.ndarray,
) -> float:
    """RMSE in Hz on jointly voiced frames, excluding unvoiced positions.

    Frames where either the prediction or target is unvoiced are excluded; the
    metric therefore never treats interpolated unvoiced F0 as a ground truth.
    """

    pred = np.asarray(predicted, dtype=np.float64)
    ref = np.asarray(target, dtype=np.float64)
    mask = np.asarray(voiced_mask, dtype=bool)
    if pred.shape != ref.shape or pred.shape != mask.shape:
        raise ValueError("F0 arrays and voiced mask must share one shape.")
    if not mask.any():
        raise ValueError("F0 RMSE requires at least one voiced frame.")
    difference = pred[mask] - ref[mask]
    return float(np.sqrt(np.mean(difference**2)))


def frame_l1(predicted: FloatArray, target: FloatArray) -> float:
    """Mean absolute error over the overlap.

    Accepts tensors or arrays: the trainer calls it with batched tensors for the
    batch-wide score and with numpy slices for the per-language breakdown, and
    both are the same quantity.  Gradients never reach here - validation runs
    under ``inference_mode`` - so converting to numpy is not a detach risk.
    """

    pred = np.asarray(predicted.detach().cpu() if isinstance(predicted, torch.Tensor) else predicted)
    ref = np.asarray(target.detach().cpu() if isinstance(target, torch.Tensor) else target)
    if pred.ndim != ref.ndim or pred.shape[0] != ref.shape[0]:
        raise ValueError("Frame L1 inputs must share batch and frame dimensions.")
    if pred.shape[1] > ref.shape[1]:
        raise ValueError("Prediction must not exceed the target frame count.")
    frames = min(pred.shape[1], ref.shape[1])
    difference = np.abs(pred[:, :frames] - ref[:, :frames])
    return float(difference.mean())
