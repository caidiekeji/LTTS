"""Masked FastSpeech2 acoustic objective with per-language reporting."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor

from my_tts.interfaces import Language
from my_tts.models.fastspeech2 import AcousticPrediction


@dataclass(frozen=True, slots=True)
class LossWeights:
    mel: float = 1.0
    duration: float = 0.1
    pitch: float = 0.1
    energy: float = 0.1

    def __post_init__(self) -> None:
        # Weights may be zero to isolate one objective during diagnostics, but
        # an all-zero combination would yield a meaningless constant loss.
        if min(self.mel, self.duration, self.pitch, self.energy) < 0:
            raise ValueError("Loss weights cannot be negative.")
        if self.mel + self.duration + self.pitch + self.energy <= 0:
            raise ValueError("At least one loss weight must be positive.")


@dataclass(frozen=True, slots=True)
class LossReport:
    total: Tensor
    components: dict[str, float]
    by_language: dict[str, float]


def _masked_l1(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Mean absolute error over valid positions only.

    Targets may be shorter than predictions; only the overlapping valid
    positions are compared, and a mismatch inside the mask is an error rather
    than a silent truncation.
    """

    if target.ndim != prediction.ndim or target.shape[0] != prediction.shape[0]:
        raise ValueError("Prediction and target batch dimensions must match.")
    if target.shape[1] > prediction.shape[1]:
        raise ValueError("Target has more frames than the prediction.")
    pred = prediction[:, : target.shape[1]]
    valid = mask[:, : target.shape[1]]
    if bool((mask[:, target.shape[1] :]).any()):
        raise ValueError("Valid mask extends beyond available targets.")
    if not bool(valid.any()):
        raise ValueError("Loss mask has no valid frames.")
    difference = (pred - target).abs()
    return difference[valid].mean()


def _masked_mse(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
    component_mask: Tensor | None = None,
) -> Tensor:
    if target.shape != prediction.shape:
        raise ValueError("Variance prediction and target must share a shape.")
    valid = mask if component_mask is None else mask & component_mask
    if not bool(valid.any()):
        raise ValueError("Loss mask has no valid positions for this component.")
    return ((prediction - target) ** 2)[valid].mean()


def aggregate_frames_to_phonemes(
    frames: Tensor,
    durations: Tensor,
    frame_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Average frame-level values inside each phoneme's duration span.

    Returns ``(averaged, count_mask)``.  ``count_mask`` is False where a phoneme
    owns no valid frame (for example a zero-frame phoneme), so those positions
    can be excluded from supervision instead of being labelled zero.
    """

    if frames.ndim != 2 or durations.ndim != 2:
        raise ValueError("Aggregation expects [batch, frames] and [batch, phonemes].")
    if frames.shape[0] != durations.shape[0]:
        raise ValueError("Frame and duration batch dimensions must match.")
    lengths = durations.sum(dim=1)
    if int(lengths.max().item()) > frames.shape[1]:
        raise ValueError("Durations reference frames beyond the available targets.")
    if frame_mask is None:
        frame_mask = torch.arange(frames.shape[1], device=frames.device).unsqueeze(
            0
        ) < lengths.unsqueeze(1)
    if frame_mask.shape != frames.shape:
        raise ValueError("Frame mask must match the frame tensor shape.")

    weights = frame_mask.to(frames.dtype)
    counts = torch.zeros_like(durations, dtype=frames.dtype)
    totals = torch.zeros_like(durations, dtype=frames.dtype)
    for index in range(durations.shape[0]):
        positions = torch.repeat_interleave(
            torch.arange(durations.shape[1], device=durations.device),
            durations[index],
        )
        if positions.numel() == 0:
            continue
        valid_frames = frames[index, : positions.numel()] * weights[index, : positions.numel()]
        totals[index].index_add_(0, positions, valid_frames)
        counts[index].index_add_(0, positions, weights[index, : positions.numel()])
    averaged = totals / counts.clamp(min=1.0)
    return averaged, counts > 0


def expand_phonemes_to_frames(
    values: Tensor,
    durations: Tensor,
    frames: int,
) -> Tensor:
    """Repeat phoneme-level values across their predicted frame spans."""

    if values.ndim != 2 or durations.shape != values.shape:
        raise ValueError("Expansion expects matching [batch, phonemes] tensors.")
    if frames < int(durations.sum(dim=1).max().item()):
        raise ValueError("Frame count is shorter than the expanded durations.")
    expanded = torch.zeros(
        (values.shape[0], frames),
        dtype=values.dtype,
        device=values.device,
    )
    for index in range(values.shape[0]):
        repeated = torch.repeat_interleave(values[index], durations[index], dim=0)
        expanded[index, : repeated.shape[0]] = repeated
    return expanded


def variance_targets(
    prediction: AcousticPrediction,
    *,
    pitch_target: Tensor,
    energy_target: Tensor,
    voiced_mask: Tensor,
) -> dict[str, Tensor | None]:
    """Build the phoneme-level masks and targets that match the variance heads.

    Frame targets are averaged over each phoneme span.  Abrupt F0/energy steps at
    phoneme edges also mark the adjacent phoneme as a boundary so those frames
    do not bias the averaged target.
    """

    durations = prediction.durations
    if durations is None:
        raise ValueError("Prediction is missing the durations used for alignment.")
    mel_mask = prediction.frame_mask
    if pitch_target.shape != mel_mask.shape or energy_target.shape != mel_mask.shape:
        raise ValueError("Frame variance targets must match the frame mask shape.")
    if voiced_mask.shape != mel_mask.shape:
        raise ValueError("Voiced mask must match the frame mask shape.")

    phoneme_pitch, pitch_count = aggregate_frames_to_phonemes(pitch_target, durations, mel_mask)
    phoneme_energy, energy_count = aggregate_frames_to_phonemes(energy_target, durations, mel_mask)
    phoneme_voiced, _ = aggregate_frames_to_phonemes(
        voiced_mask.to(pitch_target.dtype), durations, mel_mask
    )
    return {
        "pitch": phoneme_pitch,
        "energy": phoneme_energy,
        "voiced": phoneme_voiced > 0.5,
        "pitch_mask": pitch_count & prediction.phoneme_mask,
        "energy_mask": energy_count & prediction.phoneme_mask,
    }


def compute_acoustic_loss(
    prediction: AcousticPrediction,
    *,
    mel_target: Tensor,
    mel_mask: Tensor,
    duration_target: Tensor,
    duration_mask: Tensor,
    pitch_target: Tensor,
    pitch_prediction_mask: Tensor,
    voiced_mask: Tensor,
    energy_target: Tensor,
    energy_prediction_mask: Tensor,
    language_ids: Tensor,
    weights: LossWeights = LossWeights(),
) -> LossReport:
    """Combine mel L1 with masked duration/pitch/energy MSE.

    Duration objectives use ``log1p`` to match the model's inverse transform.
    Pitch and energy heads predict one value per phoneme, so frame-level targets
    are first averaged over each phoneme span.  Pitch is only supervised where
    the phone is voiced and energy where it owns at least one valid frame.
    Per-language values are computed separately from the same valid positions
    for logging.
    """

    if duration_target.shape != prediction.duration_prediction.shape:
        raise ValueError("Duration prediction and target must share a shape.")

    phones = variance_targets(
        prediction,
        pitch_target=pitch_target,
        energy_target=energy_target,
        voiced_mask=voiced_mask,
    )
    mel_loss = _masked_l1(prediction.mel, mel_target, mel_mask)
    duration_loss = _masked_mse(
        prediction.duration_prediction,
        torch.log1p(duration_target.to(torch.float32)),
        duration_mask,
    )
    pitch_loss = _masked_mse(
        prediction.pitch_prediction,
        phones["pitch"],
        phones["pitch_mask"],
        phones["voiced"],
    )
    energy_loss = _masked_mse(
        prediction.energy_prediction,
        phones["energy"],
        phones["energy_mask"],
    )
    total = (
        weights.mel * mel_loss
        + weights.duration * duration_loss
        + weights.pitch * pitch_loss
        + weights.energy * energy_loss
    )

    by_language: dict[str, float] = {}
    log_duration_target = torch.log1p(duration_target.to(torch.float32))
    for language in (Language.ZH, Language.EN):
        language_positions = language_ids == int(language)
        batch_language = language_positions.any(dim=1)
        phoneme_mask = duration_mask & language_positions
        if bool(phoneme_mask.any()):
            by_language[f"{language.name}_duration_mse"] = float(
                _masked_mse(
                    prediction.duration_prediction,
                    log_duration_target,
                    phoneme_mask,
                ).detach()
            )
        # Mel supervision and pitch are frame-level; a batch item's language
        # frames are selected wherever that language is present in its text.
        frame_language = batch_language.unsqueeze(1) & mel_mask[:, : mel_target.shape[1]]
        if bool(frame_language.any()):
            by_language[f"{language.name}_mel_l1"] = float(
                _masked_l1(prediction.mel, mel_target, frame_language).detach()
            )
            pitch_language = (
                language_positions
                & phones["pitch_mask"]
                & phones["voiced"]
            )
            if bool(pitch_language.any()):
                by_language[f"{language.name}_pitch_mse"] = float(
                    _masked_mse(
                        prediction.pitch_prediction,
                        phones["pitch"],
                        pitch_language,
                    ).detach()
                )

    return LossReport(
        total=total,
        components={
            "mel_l1": float(mel_loss.detach()),
            "duration_mse": float(duration_loss.detach()),
            "pitch_mse": float(pitch_loss.detach()),
            "energy_mse": float(energy_loss.detach()),
        },
        by_language=by_language,
    )


def gradient_norm(parameters) -> float:
    """Report the total gradient norm; clipping is performed by the trainer."""

    total = torch.sqrt(
        sum(
            (parameter.grad.detach().norm(2) ** 2)
            for parameter in parameters
            if parameter.grad is not None
        )
    )
    return float(total)
