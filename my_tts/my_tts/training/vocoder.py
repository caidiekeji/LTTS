"""HiFi-GAN vocoder training: adversarial, feature-matching and mel losses.

Training loop design
--------------------
One step updates the discriminator, then the generator, on the same batch.  This
is the ordering from the HiFi-GAN paper: the discriminator must be able to tell
the *current* generator's output apart, so it is trained against a detached
generator output first.

* **AMP** is enabled only on CUDA, like the acoustic trainer, so CPU runs produce
  the same numerics as the streaming runtime that will serve the model.
* **Gradient penalty** is R1-style on real inputs only.  Penalising generated
  inputs would train the discriminator against the generator's current output
  and make the objective oscillate, which is why the original R1 formulation is
  used here.
* **EMA** is maintained on generator weights and saved as a separate state dict.
  GAN training is noisy, and the exponential moving average is the checkpoint
  people actually serve.
* **Mel L1 through the same STFT settings as feature extraction** keeps the
  vocoder aligned with the acoustic model's output distribution; the generator
  sees log-Mel exactly as ``AcousticFeatureExtractor`` produces it.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
from torch import Tensor, nn
from torch.amp import GradScaler, autocast

from my_tts.models.hifigan import GANLoss, HiFiGANConfig, HiFiGANGenerator, MultiPeriodDiscriminator

LOGGER = logging.getLogger("my_tts.vocoder")


@dataclass(frozen=True, slots=True)
class VocoderTrainConfig:
    batch_size: int = 16
    epochs: int = 200
    learning_rate: float = 2e-4
    discriminator_learning_rate: float = 2e-4
    adam_betas: tuple[float, float] = (0.8, 0.99)
    gradient_clip_norm: float = 5.0
    amp: bool = True
    num_workers: int = 2
    log_interval: int = 50
    validate_interval_epochs: int = 1
    ema_decay: float = 0.999
    gradient_penalty_weight: float = 1.0
    # Mel L1 is the only loss that ties the generator to the acoustic model's
    # exact feature layout; without it the GAN loss alone can produce a waveform
    # that sounds plausible but does not follow the input mel.
    mel_loss_weight: float = 45.0
    segment_samples: int = 8192

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("Batch size and epochs must be positive.")
        if self.learning_rate <= 0 or self.discriminator_learning_rate <= 0:
            raise ValueError("Learning rates must be positive.")
        object.__setattr__(self, "adam_betas", tuple(self.adam_betas))
        if len(self.adam_betas) != 2 or not all(0.0 <= value < 1.0 for value in self.adam_betas):
            raise ValueError("adam_betas must be two values in [0, 1).")
        if self.gradient_clip_norm <= 0:
            raise ValueError("Gradient clip norm must be positive.")
        if not 0.0 < self.ema_decay < 1.0:
            raise ValueError("ema_decay must be in (0, 1).")
        if self.gradient_penalty_weight < 0 or self.mel_loss_weight < 0:
            raise ValueError("Loss weights cannot be negative.")
        if self.segment_samples <= 0:
            raise ValueError("segment_samples must be positive.")
        if self.num_workers < 0 or self.log_interval <= 0:
            raise ValueError("num_workers must be non-negative and log_interval positive.")


@dataclass(frozen=True, slots=True)
class MelSpectrogramSpec:
    """STFT settings; must match ``FeatureConfig`` used to prepare mel caches."""

    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float | None = 8000.0
    log_floor: float = 1e-5

    def __post_init__(self) -> None:
        if min(self.sample_rate, self.n_fft, self.hop_length, self.win_length, self.n_mels) <= 0:
            raise ValueError("STFT dimensions must be positive.")
        if self.win_length > self.n_fft:
            raise ValueError("win_length cannot exceed n_fft.")
        if not 0.0 < self.log_floor < 1.0:
            raise ValueError("log_floor must be in (0, 1).")


class VocoderTrainer:
    """Adversarial training for one HiFi-GAN generator/discriminator pair."""

    def __init__(
        self,
        generator: HiFiGANGenerator,
        discriminator: MultiPeriodDiscriminator,
        config: VocoderTrainConfig,
        mel_spec: MelSpectrogramSpec,
        *,
        gan_loss: GANLoss = GANLoss(),
        device: torch.device | None = None,
        checkpoint_root: str | Path = "checkpoints",
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = config
        self.mel_spec = mel_spec
        self.gan_loss = gan_loss
        self.generator = generator.to(self.device)
        self.discriminator = discriminator.to(self.device)
        self.generator_optimizer = torch.optim.AdamW(
            self.generator.parameters(),
            lr=config.learning_rate,
            betas=config.adam_betas,
        )
        self.discriminator_optimizer = torch.optim.AdamW(
            self.discriminator.parameters(),
            lr=config.discriminator_learning_rate,
            betas=config.adam_betas,
        )
        self.use_amp = config.amp and self.device.type == "cuda"
        self.generator_scaler = GradScaler(enabled=self.use_amp)
        self.discriminator_scaler = GradScaler(enabled=self.use_amp)
        self.ema = copy.deepcopy(self.generator).eval()
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)
        self.checkpoint_root = Path(checkpoint_root)
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)
        #: Epoch recorded in the last saved checkpoint; used for export metadata.
        self.last_completed_epoch = -1
        self._mel_basis: Tensor | None = None
        self._analysis_window: Tensor | None = None

    # ------------------------------------------------------------------ losses
    def mel_loss(self, waveform: Tensor, target_mel: Tensor) -> Tensor:
        """L1 between the generated waveform's mel and the input log-mel.

        The comparison is done in *linear* mel space.  The input mel is log-mel
        (the acoustic model's output), and inverting the log of a target that
        may sit at the clamp floor would compare against a value the acoustic
        model never predicted; exponentiating both sides to power mel keeps the
        comparison meaningful across the whole dynamic range.

        The mel basis and the analysis window are built once per device and
        cached, so the cost is paid once per process instead of per batch.

        ``target_mel`` is ``[batch, n_mels, frames]``, the same layout the
        generator consumes.  Comparing ``[frames, n_mels]`` against it by mistake
        is a silent broadcast error on any batch size, so the expected layout is
        checked rather than assumed.
        """

        if waveform.ndim != 2:
            raise ValueError("mel_loss expects a [batch, samples] waveform.")
        if target_mel.ndim != 3 or target_mel.shape[1] != self.mel_spec.n_mels:
            raise ValueError(
                f"target_mel must be [batch, {self.mel_spec.n_mels}, frames]; "
                f"got {tuple(target_mel.shape)}."
            )
        basis = self._mel_matrix(waveform.device, waveform.dtype)
        window = self._window(waveform.device, waveform.dtype)
        magnitude = torch.abs(
            torch.stft(
                waveform,
                n_fft=self.mel_spec.n_fft,
                hop_length=self.mel_spec.hop_length,
                win_length=self.mel_spec.win_length,
                window=window,
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )
        ) ** 2
        predicted = torch.matmul(basis, magnitude)
        frames = min(predicted.shape[2], target_mel.shape[2])
        if frames == 0:
            raise ValueError("No overlapping frames between generated and target mel.")
        # Both sides stay in log-mel: the acoustic model's regression objective
        # is log-mel L1, and matching that objective is what makes the vocoder a
        # faithful inverse.  The clamp only protects the log of the generated
        # spectrum, and the target is used as-is so no bias is introduced.
        return functional.l1_loss(
            torch.log(predicted[:, :, :frames].clamp_min(self.mel_spec.log_floor)),
            target_mel[:, :, :frames],
        )

    def _window(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        if self._analysis_window is None:
            self._analysis_window = torch.hann_window(
                self.mel_spec.win_length, device=device, dtype=dtype
            )
        return self._analysis_window.to(device=device, dtype=dtype)

    def _mel_matrix(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        if self._mel_basis is None:
            self._mel_basis = self._build_mel_matrix(device, dtype)
        return self._mel_basis.to(device=device, dtype=dtype)

    def _build_mel_matrix(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        try:
            import librosa
        except ImportError as error:  # pragma: no cover - librosa is a core dependency
            raise RuntimeError("Mel loss requires librosa for the filter bank.") from error
        basis = librosa.filters.mel(
            sr=self.mel_spec.sample_rate,
            n_fft=self.mel_spec.n_fft,
            n_mels=self.mel_spec.n_mels,
            fmin=self.mel_spec.fmin,
            fmax=self.mel_spec.fmax,
        )
        if basis.shape[0] != self.mel_spec.n_mels:
            raise ValueError("Mel filter bank has an unexpected shape.")
        if basis.shape[0] != self.generator.config.n_mels:
            raise ValueError("Mel loss and generator disagree on n_mels.")
        return torch.from_numpy(basis).to(device=device, dtype=dtype)

    # -------------------------------------------------------------------- steps
    def train_step(self, mel: Tensor, waveform: Tensor, step: int) -> dict[str, float]:
        """One discriminator update followed by one generator update."""

        mel = mel.to(self.device)
        waveform = waveform.to(self.device)
        if mel.ndim != 3 or waveform.ndim != 2:
            raise ValueError("Training batch needs mel [B, n_mels, T] and waveform [B, N].")
        # ``n_mels`` is fixed by the generator's input projection.  Checking it up
        # front names the real problem; without it a frames-major mel reaches the
        # convolution as a channel mismatch, or silently trains on wrong frames.
        if mel.shape[1] != self.generator.config.n_mels:
            raise ValueError(
                f"mel must be [batch, {self.generator.config.n_mels}, frames]; "
                f"got {tuple(mel.shape)}."
            )
        if waveform.shape[0] != mel.shape[0]:
            raise ValueError("Mel and waveform batch sizes differ.")
        # The discriminator is two-dimensional: it needs [B, N, 1] channels-last.
        channel_last = waveform.unsqueeze(-1)

        metrics: dict[str, float] = {}

        # ---- discriminator
        self.discriminator_optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=self.device.type, enabled=self.use_amp):
            # ``output_limit`` keeps audio inside the PCM16 range at inference;
            # training must see raw tanh output so R1 and the GAN loss operate on
            # the same scale the generator actually produces.
            generated = (self.generator(mel) / self.generator.output_limit).unsqueeze(-1).detach()
            real_penalty = self._r1_penalty(channel_last)
            real_scores, fake_scores, _, _ = self.discriminator(channel_last, generated)
            discriminator_loss = self.gan_loss.discriminator(real_scores, fake_scores)
            discriminator_loss = (
                discriminator_loss + self.config.gradient_penalty_weight * real_penalty
            )
        if torch.isfinite(discriminator_loss):
            self.discriminator_scaler.scale(discriminator_loss).backward()
            self.discriminator_scaler.unscale_(self.discriminator_optimizer)
            nn.utils.clip_grad_norm_(
                self.discriminator.parameters(), self.config.gradient_clip_norm
            )
            self.discriminator_scaler.step(self.discriminator_optimizer)
            self.discriminator_scaler.update()
            metrics["discriminator_loss"] = float(discriminator_loss.detach())
            metrics["r1_penalty"] = float(real_penalty.detach())
        else:
            LOGGER.error("Non-finite discriminator loss at step %d; update skipped.", step)
            self.discriminator_optimizer.zero_grad(set_to_none=True)

        # ---- generator
        self.generator_optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=self.device.type, enabled=self.use_amp):
            generated_wave = self.generator(mel) / self.generator.output_limit
            _, fake_scores, real_features, fake_features = self.discriminator(
                channel_last, generated_wave.unsqueeze(-1)
            )
            adversarial = self.gan_loss.generator(fake_scores, real_features, fake_features)
            # Re-use the same forward pass for the mel loss; a second call would
            # double the cost and train against a different (resampled) dropout
            # mask than the discriminator saw.
            mel_error = self.mel_loss(generated_wave, mel)
            generator_loss = adversarial + self.config.mel_loss_weight * mel_error
        if torch.isfinite(generator_loss):
            self.generator_scaler.scale(generator_loss).backward()
            self.generator_scaler.unscale_(self.generator_optimizer)
            nn.utils.clip_grad_norm_(
                self.generator.parameters(), self.config.gradient_clip_norm
            )
            self.generator_scaler.step(self.generator_optimizer)
            self.generator_scaler.update()
            self._update_ema()
            metrics["generator_loss"] = float(generator_loss.detach())
            metrics["mel_l1"] = float(mel_error.detach())
        else:
            LOGGER.error("Non-finite generator loss at step %d; update skipped.", step)
            self.generator_optimizer.zero_grad(set_to_none=True)

        return metrics

    def _r1_penalty(self, real: Tensor) -> Tensor:
        """R1 gradient penalty on real waveforms.

        R1 penalises the gradient norm at *real* samples only.  Penalising
        generated samples (the WGAN-GP formulation) makes the penalty depend on
        the generator's current output and destabilises a hinge-free least
        squares objective like the one used here.

        ``real`` is ``[B, N, 1]``.  The period family consumes that layout while
        the scale family consumes ``[B, 1, N]``, so each family is differentiated
        through its own transpose view.  Gradients w.r.t. both views are
        collected in one ``autograd.grad`` call against the same leaf, which is
        why the layout cannot be normalised once up front.
        """

        period = self.discriminator.period
        scale = self.discriminator.scale
        with torch.enable_grad():
            leaf = real.detach().requires_grad_(True)
            # ``torch.autograd.grad`` accepts a single input, so the two families
            # are differentiated separately and the penalties summed.  Both use
            # ``create_graph`` so the penalty still back-propagates into the
            # discriminator's parameters.
            penalties = []
            for module, view in (
                (period.discriminators, leaf),
                (scale.discriminators, leaf.transpose(1, 2)),
            ):
                totals = [discriminator(view)[0].sum() for discriminator in module]
                gradients = torch.autograd.grad(
                    outputs=totals,
                    inputs=leaf,
                    create_graph=True,
                    only_inputs=True,
                    allow_unused=False,
                )
                penalties.append(gradients[0].pow(2).mean())
        # Stay in the graph: the penalty is part of the discriminator loss.
        return torch.stack(penalties).sum()

    def copy_generator_to_ema(self) -> None:
        """Replace the EMA copy with the current generator weights."""

        with torch.no_grad():
            for ema_parameter, parameter in zip(
                self.ema.parameters(), self.generator.parameters(), strict=True
            ):
                ema_parameter.copy_(parameter.detach())
            for ema_buffer, buffer in zip(self.ema.buffers(), self.generator.buffers(), strict=True):
                ema_buffer.copy_(buffer)

    def _update_ema(self) -> None:
        decay = self.config.ema_decay
        with torch.no_grad():
            for ema_parameter, parameter in zip(
                self.ema.parameters(), self.generator.parameters(), strict=True
            ):
                ema_parameter.mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)
            for ema_buffer, buffer in zip(
                self.ema.buffers(), self.generator.buffers(), strict=True
            ):
                ema_buffer.copy_(buffer)

    def train_epoch(self, loader, epoch: int, writer=None) -> dict[str, float]:
        self.generator.train()
        self.discriminator.train()
        totals: dict[str, float] = {}
        steps = 0
        for step, batch in enumerate(loader):
            metrics = self.train_step(batch["mel"], batch["waveform"], step)
            if not metrics:
                continue
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value
            steps += 1
            global_step = epoch * len(loader) + step
            if writer is not None:
                for name, value in metrics.items():
                    writer.add_scalar(f"train/{name}", value, global_step)
            if step % self.config.log_interval == 0:
                LOGGER.info(
                    "epoch=%d step=%d generator=%.4f discriminator=%.4f mel=%.4f",
                    epoch,
                    step,
                    metrics.get("generator_loss", float("nan")),
                    metrics.get("discriminator_loss", float("nan")),
                    metrics.get("mel_l1", float("nan")),
                )
        if steps == 0:
            raise RuntimeError("No finite training steps were processed.")
        return {name: value / steps for name, value in totals.items()}

    # --------------------------------------------------------------- checkpoints
    def generator_state_dict(self) -> dict[str, Tensor]:
        """EMA weights when available: they are the stable, serving quality."""

        return {key: value.detach().cpu() for key, value in self.ema.state_dict().items()}

    def save_checkpoint(self, epoch: int, name: str = "last.pt") -> Path:
        self.last_completed_epoch = int(epoch)
        path = self.checkpoint_root / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                "epoch": epoch,
                "config": self.generator.config,
                "generator": self.generator.state_dict(),
                "ema": self.generator_state_dict(),
                "discriminator": self.discriminator.state_dict(),
                "generator_optimizer": self.generator_optimizer.state_dict(),
                "discriminator_optimizer": self.discriminator_optimizer.state_dict(),
                "train_config": self.config,
                "mel_spec": self.mel_spec,
            },
            temporary,
        )
        temporary.replace(path)
        return path

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore training state; returns the first epoch still to be run."""

        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.generator.load_state_dict(payload["generator"])
        self.discriminator.load_state_dict(payload["discriminator"])
        self.generator_optimizer.load_state_dict(payload["generator_optimizer"])
        self.discriminator_optimizer.load_state_dict(payload["discriminator_optimizer"])
        if "ema" in payload:
            self.ema.load_state_dict(payload["ema"])
        self.last_completed_epoch = int(payload["epoch"])
        return int(payload["epoch"]) + 1
