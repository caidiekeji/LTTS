"""FastSpeech2 training loop: AMP, Noam schedule, clipping and validation."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.amp import GradScaler, autocast

from my_tts.interfaces import Language
from my_tts.training.losses import (
    LossReport,
    LossWeights,
    compute_acoustic_loss,
    expand_phonemes_to_frames,
)
from my_tts.training.metrics import f0_rmse, frame_l1, mel_mcd
from my_tts.training.scheduler import NoamLRScheduler

LOGGER = logging.getLogger("my_tts.training")


@dataclass(frozen=True, slots=True)
class TrainConfig:
    batch_size: int = 16
    epochs: int = 200
    warmup_steps: int = 4000
    gradient_clip_norm: float = 1.0
    amp: bool = True
    num_workers: int = 2
    log_interval: int = 50
    validate_interval_epochs: int = 1

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.epochs <= 0 or self.warmup_steps <= 0:
            raise ValueError("Batch size, epochs and warmup must be positive.")
        if self.gradient_clip_norm <= 0:
            raise ValueError("Gradient clip norm must be positive.")
        if self.num_workers < 0 or self.log_interval <= 0:
            raise ValueError("num_workers must be non-negative and log_interval positive.")


@dataclass(frozen=True, slots=True)
class ValidationReport:
    mel_l1: float
    mel_mcd_approx_db: float
    f0_rmse_hz: float
    by_language_mel_l1: dict[str, float]


def _move(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, Tensor) else value
        for key, value in batch.items()
    }


class FastSpeech2Trainer:
    """Train the shared bilingual acoustic model.

    AMP is enabled only on CUDA, because CPU autocast mixes dtypes in ways that
    produce different numerics from the streaming runtime.  The prediction width
    matches the mel target width exactly, so mel supervision covers every target
    frame and no valid label is silently truncated.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_config: TrainConfig,
        loss_weights: LossWeights,
        *,
        device: torch.device | None = None,
        checkpoint_root: str | Path = "checkpoints",
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.config = train_config
        self.loss_weights = loss_weights
        # Deployment metadata (mel layout, vocabulary size) belongs to the caller:
        # the trainer knows the architecture but not which corpus was used, and a
        # guessed n_mels/hop_length would silently mis-serve the model.
        self.meta: dict[str, Any] = dict(meta or {})
        self.use_amp = train_config.amp and self.device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)
        self.scheduler = NoamLRScheduler(
            optimizer,
            d_model=int(getattr(model, "config").d_model),
            warmup_steps=train_config.warmup_steps,
        )
        self.checkpoint_root = Path(checkpoint_root)
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)

    def _forward_loss(self, batch: dict[str, Any]) -> tuple[Tensor, LossReport]:
        prediction = self.model(
            batch["phoneme_ids"],
            batch["language_ids"],
            batch["phoneme_mask"],
            durations=batch["duration"],
            pitch=batch["pitch"],
            energy=batch["energy"],
        )
        report = compute_acoustic_loss(
            prediction,
            mel_target=batch["mel"],
            mel_mask=batch["mel_mask"],
            duration_target=batch["duration"],
            duration_mask=batch["phoneme_mask"],
            pitch_target=batch["pitch"],
            pitch_prediction_mask=batch["phoneme_mask"],
            voiced_mask=batch["voiced_mask"],
            energy_target=batch["energy"],
            energy_prediction_mask=batch["phoneme_mask"],
            language_ids=batch["language_ids"],
            weights=self.loss_weights,
        )
        # Pitch loss is masked to jointly voiced frames inside compute_acoustic_loss,
        # so unvoiced frames cannot be mistaken for zero-pitch targets.
        return report.total, report

    def train_epoch(self, loader, epoch: int, writer=None) -> dict[str, float]:
        self.model.train()
        totals: defaultdict[str, float] = defaultdict(float)
        steps = 0
        for step, batch in enumerate(loader):
            batch = _move(batch, self.device)
            self.optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=self.device.type, enabled=self.use_amp):
                loss, report = self._forward_loss(batch)
            if not torch.isfinite(loss):
                # Skip corrupt batches loudly rather than silently polluting the
                # optimizer with NaN parameters.
                LOGGER.error("Non-finite loss at epoch %d step %d; batch skipped.", epoch, step)
                self.optimizer.zero_grad(set_to_none=True)
                continue
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.gradient_clip_norm,
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            totals["loss"] += float(loss.detach())
            for name, value in report.components.items():
                totals[name] += value
            for name, value in report.by_language.items():
                totals[name] += value
            steps += 1

            global_step = epoch * len(loader) + step
            if writer is not None:
                writer.add_scalar("train/loss", float(loss.detach()), global_step)
                writer.add_scalar(
                    "train/lr",
                    self.optimizer.param_groups[0]["lr"],
                    global_step,
                )
            if step % self.config.log_interval == 0:
                LOGGER.info(
                    "epoch=%d step=%d loss=%.4f mel=%.4f dur=%.4f pitch=%.4f energy=%.4f lr=%.2e",
                    epoch,
                    step,
                    float(loss.detach()),
                    report.components["mel_l1"],
                    report.components["duration_mse"],
                    report.components["pitch_mse"],
                    report.components["energy_mse"],
                    self.optimizer.param_groups[0]["lr"],
                )
        if steps == 0:
            raise RuntimeError("No finite training batches were processed.")
        return {name: value / steps for name, value in totals.items()}

    @torch.inference_mode()
    def validate(self, loader) -> ValidationReport:
        """Evaluate with teacher-forced durations on real Mel targets.

        Mel-MCD is an approximation because the source features are log-Mel, not
        MFCCs; the report name keeps that distinction visible.
        """

        self.model.eval()
        mel_errors: list[float] = []
        mcd_scores: list[float] = []
        f0_scores: list[float] = []
        by_language: defaultdict[str, list[float]] = defaultdict(list)
        for batch in loader:
            batch = _move(batch, self.device)
            prediction = self.model(
                batch["phoneme_ids"],
                batch["language_ids"],
                batch["phoneme_mask"],
                durations=batch["duration"],
                pitch=batch["pitch"],
                energy=batch["energy"],
            )
            mel_target = batch["mel"]
            valid_frames = min(prediction.mel.shape[1], mel_target.shape[1])
            pred_mel = prediction.mel[:, :valid_frames]
            target_mel = mel_target[:, :valid_frames]
            mask = batch["mel_mask"][:, :valid_frames]
            mel_errors.append(frame_l1(pred_mel[mask], target_mel[mask]))
            # Variance heads are phoneme-level; project predictions onto frames
            # with the same durations the model used before comparing to F0.
            frame_pitch = expand_phonemes_to_frames(
                prediction.pitch_prediction.detach(),
                prediction.durations,
                prediction.mel.shape[1],
            )
            for index in range(pred_mel.shape[0]):
                valid = mask[index].cpu().numpy()
                frames = int(valid.sum())
                if frames < 4:
                    continue
                pred_item = pred_mel[index][valid].float().cpu().numpy()
                target_item = target_mel[index][valid].float().cpu().numpy()
                mcd_scores.append(mel_mcd(pred_item, target_item))
                pitch_mask = valid & batch["voiced_mask"][index][:valid_frames].cpu().numpy()
                if pitch_mask.any():
                    f0_scores.append(
                        f0_rmse(
                            frame_pitch[index, :valid_frames].float().cpu().numpy(),
                            batch["pitch"][index][:valid_frames].float().cpu().numpy(),
                            pitch_mask,
                        )
                    )
                languages = set(batch["language_ids"][index].cpu().tolist())
                for language in (Language.ZH, Language.EN):
                    if int(language) in languages:
                        by_language[language.name].append(
                            frame_l1(pred_item, target_item)
                        )
        if not mel_errors:
            raise RuntimeError("Validation loader produced no batches.")
        return ValidationReport(
            mel_l1=float(np.mean(mel_errors)),
            mel_mcd_approx_db=float(np.mean(mcd_scores)) if mcd_scores else float("nan"),
            f0_rmse_hz=float(np.mean(f0_scores)) if f0_scores else float("nan"),
            by_language_mel_l1={
                name: float(np.mean(values)) for name, values in by_language.items()
            },
        )

    def save_checkpoint(self, epoch: int, name: str = "last.pt") -> Path:
        """Write one checkpoint serving both resume and deployment.

        The file carries a resumable block (optimizer/scheduler/scaler) *and* the
        self-describing ``kind``/``config``/``model``/``meta`` layout that
        ``my_tts.runtime`` loads.  Training used to emit only the resumable block,
        so a freshly trained model could not be served without an ad-hoc
        conversion step - a gap that only shows up at deployment time.
        """

        path = self.checkpoint_root / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        model_config = getattr(self.model, "config", None)
        if model_config is None:
            raise RuntimeError("Cannot checkpoint a model without a config attribute.")
        torch.save(
            {
                "kind": "acoustic",
                # ``asdict`` keeps the payload plain data so it can be read with
                # ``weights_only=True`` at the service boundary.
                "config": asdict(model_config),
                "model": self.model.state_dict(),
                "meta": self.meta,
                "epoch": epoch,
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
                "train_config": asdict(self.config),
                "loss_weights": asdict(self.loss_weights),
            },
            temporary,
        )
        # Atomic replacement prevents a partially written checkpoint from being
        # mistaken for a resumable one after a crash.
        temporary.replace(path)
        return path

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore state and return the first epoch that is still to be run."""

        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.scaler.load_state_dict(payload["scaler"])
        # The stored value is the completed epoch; callers continue at the next.
        return int(payload["epoch"]) + 1


def build_tensorboard_writer(log_dir: str | Path):
    """Create a TensorBoard writer lazily so training can run without it."""

    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(log_dir=str(log_dir))
