"""HiFi-GAN generator and multi-period discriminator."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from my_tts.models.modules import MultiReceptiveFieldFusion


@dataclass(frozen=True, slots=True)
class HiFiGANConfig:
    n_mels: int = 80
    upsample_rates: tuple[int, ...] = (8, 8, 2, 2)
    upsample_kernel_sizes: tuple[int, ...] = (16, 16, 4, 4)
    upsample_initial_channel: int = 512
    # Parallel residual branches *inside one upsampling stage*, following HiFi-GAN
    # V1.  These are deliberately not one-per-stage: every stage runs all three
    # kernels and sums their outputs (the MRF design), so the two lengths are
    # independent - V1 has four stages and three kernels.
    resblock_kernel_sizes: tuple[int, ...] = (3, 7, 11)
    # Either one pattern shared by every branch (V1's ``(1, 3, 5)``) or one
    # pattern per branch.  Both are accepted; see ``MultiReceptiveFieldFusion``.
    resblock_dilations: tuple[int, ...] | tuple[tuple[int, ...], ...] = (1, 3, 5)
    leaky_relu_slope: float = 0.1
    discriminator_periods: tuple[int, ...] = (2, 3, 5, 7, 11)

    def __post_init__(self) -> None:
        if len(self.upsample_rates) != len(self.upsample_kernel_sizes):
            raise ValueError("Upsample rates and kernel sizes must have equal length.")
        if any(rate <= 0 for rate in self.upsample_rates):
            raise ValueError("Upsample rates must be positive.")
        if any(
            kernel <= rate
            for kernel, rate in zip(self.upsample_kernel_sizes, self.upsample_rates)
        ):
            raise ValueError("Each upsampling kernel must exceed its rate.")
        if self.n_mels <= 0 or self.upsample_initial_channel <= 0:
            raise ValueError("Generator dimensions must be positive.")
        # ``resblock_dilations`` may be one shared pattern or one per branch.  A
        # single shared pattern is legitimate over any number of branches, so the
        # length equality is only required for the per-branch form.
        if not self.resblock_dilations:
            raise ValueError("At least one dilation pattern is required.")
        if not all(isinstance(item, int) for item in self.resblock_dilations):
            if len(self.resblock_dilations) != len(self.resblock_kernel_sizes):
                raise ValueError(
                    f"resblock_dilations has {len(self.resblock_dilations)} per-branch "
                    f"entries but resblock_kernel_sizes has "
                    f"{len(self.resblock_kernel_sizes)}; supply either one shared "
                    "pattern or exactly one pattern per kernel."
                )
        # Zero residual branches would make MRF a pass-through and zero stages
        # would drop upsampling entirely; both produce a generator whose output
        # length no longer equals ``frames * hop_length``.
        if not self.resblock_kernel_sizes:
            raise ValueError("At least one residual kernel size is required.")
        # Implicit truncation would silently drop whole upsampling stages, which
        # makes frames * hop_length - and the streaming sample contract - wrong.
        if len(self.upsample_rates) == 0:
            raise ValueError("At least one upsampling stage is required.")
        if self.upsample_initial_channel % (2 ** len(self.upsample_rates)):
            raise ValueError(
                "upsample_initial_channel must be divisible by 2 ** len(upsample_rates); "
                f"got {self.upsample_initial_channel} over {len(self.upsample_rates)} "
                "stages, which would truncate the channel width to zero."
            )

    @property
    def hop_length(self) -> int:
        product = 1
        for rate in self.upsample_rates:
            product *= rate
        return product


class HiFiGANGenerator(nn.Module):
    """Mel-to-waveform generator; output length is ``frames * hop_length``."""

    # Upper bound applied to the tanh output.  Inference wrappers lower it to
    # keep blended audio inside the PCM16 range; training keeps the unbounded
    # tanh output.  A buffer (not a float) so it follows ``.to(device)`` and is
    # captured correctly by ONNX export instead of being frozen at trace time.
    output_limit: Tensor

    def __init__(self, config: HiFiGANConfig) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("output_limit", torch.ones(1, dtype=torch.float32))
        self.input_projection = nn.Conv1d(
            config.n_mels,
            config.upsample_initial_channel,
            7,
            padding=3,
        )
        self.upsampling = nn.ModuleList()
        self.residual_fusions = nn.ModuleList()
        channels = config.upsample_initial_channel
        for rate, upsample_kernel in zip(
            config.upsample_rates, config.upsample_kernel_sizes, strict=True
        ):
            next_channels = channels // 2
            # upsample_kernel = 2 * rate makes every stage expand by exactly
            # ``rate`` with "same"-style padding; output length is then exactly
            # ``frames * hop_length`` for every input length, which is what the
            # streaming sample contract requires.
            if upsample_kernel != 2 * rate:
                raise ValueError(
                    f"Upsample kernel {upsample_kernel} must be twice its rate {rate}."
                )
            self.upsampling.append(
                nn.Sequential(
                    # Length algebra for kernel = 2*rate, padding = rate//2:
                    #   L_out = (L_in - 1) * rate - 2 * (rate // 2) + 2 * rate
                    # An even rate gives exactly L_in * rate; an odd rate gives
                    # L_in * rate - 1, so it needs one extra trailing column.
                    nn.ConstantPad1d((0, 1), 0.0) if rate % 2 else nn.Identity(),
                    nn.ConvTranspose1d(
                        channels,
                        next_channels,
                        upsample_kernel,
                        stride=rate,
                        padding=(upsample_kernel - rate) // 2,
                        output_padding=0,
                    ),
                )
            )
            # HiFi-GAN V1 runs *every* residual branch at *every* stage and sums
            # them (the MRF).  Binding one branch per stage - as this did while
            # the config carried a single-kernel comment - silently turned MRF
            # into a single residual block, which is a different, weaker vocoder
            # than the published one and made V1's (3, 7, 11) kernels over four
            # stages unrepresentable.
            self.residual_fusions.append(
                MultiReceptiveFieldFusion(
                    next_channels, config.resblock_kernel_sizes, config.resblock_dilations
                )
            )
            channels = next_channels
        self.output_layer = nn.Sequential(
            nn.LeakyReLU(config.leaky_relu_slope),
            # A 1-tap output projection cannot change the length, so the exact
            # ``frames * hop_length`` contract survives the final layer.
            nn.Conv1d(channels, 1, 1),
            # tanh bounds training-forward output and removes full-scale wrap
            # risk at the PCM16 conversion boundary.
            nn.Tanh(),
        )

    def forward(self, mel: Tensor) -> Tensor:
        if mel.ndim != 3 or mel.shape[1] != self.config.n_mels:
            raise ValueError("Generator expects mel shaped [batch, n_mels, frames].")
        # The input projection is a 7-tap convolution; zero padding keeps the
        # length exact at both edges.
        hidden = self.input_projection(mel)
        for upsample, fusion in zip(self.upsampling, self.residual_fusions):
            hidden = fusion(torch.nn.functional.leaky_relu(upsample(hidden), 0.1))
        waveform = self.output_layer(hidden).squeeze(1)
        expected = mel.shape[2] * self.config.hop_length
        if waveform.shape[1] != expected:
            raise RuntimeError(
                f"Generator produced {waveform.shape[1]} samples for "
                f"{mel.shape[2]} frames; expected {expected}."
            )
        return waveform * self.output_limit.to(dtype=waveform.dtype)


class PeriodDiscriminator(nn.Module):
    """Discriminate two-dimensional views of one periodic waveform sample."""

    def __init__(self, period: int) -> None:
        super().__init__()
        if period <= 1:
            raise ValueError("Discriminator period must exceed one.")
        self.period = period
        self.layers = nn.ModuleList(
            nn.Conv2d(in_channel, out_channel, kernel, stride=stride, padding=padding)
            for in_channel, out_channel, kernel, stride, padding in (
                (1, 32, (5, 1), (3, 1), (2, 0)),
                (32, 128, (5, 1), (3, 1), (2, 0)),
                (128, 512, (5, 1), (3, 1), (2, 0)),
                (512, 1024, (5, 1), (3, 1), (2, 0)),
                (1024, 1024, (5, 1), 1, (2, 0)),
            )
        )
        self.output_layer = nn.Conv2d(1024, 1, (3, 1), 1, (1, 0))

    def forward(self, waveform: Tensor) -> tuple[Tensor, list[Tensor]]:
        batch, samples, channels = waveform.shape
        if channels != 1:
            raise ValueError("Discriminator expects mono [batch, samples, 1] input.")
        padding = (self.period - samples % self.period) % self.period
        waveform = waveform.transpose(1, 2)
        if padding:
            if padding >= samples:
                # Reflect padding cannot exceed the input length; for a very
                # short waveform, replicate instead of raising.
                waveform = torch.nn.functional.pad(waveform, (0, padding), "replicate")
            else:
                waveform = torch.nn.functional.pad(waveform, (0, padding), "reflect")
        length = waveform.shape[-1] // self.period
        view = waveform.reshape(batch, 1, length, self.period)

        features: list[Tensor] = []
        for layer in self.layers:
            view = torch.nn.functional.leaky_relu(layer(view), 0.1)
            features.append(view)
        return self.output_layer(view), features


class MultiPeriodDiscriminator(nn.Module):
    """HiFi-GAN training discriminator over several waveform periods."""

    def __init__(self, periods: tuple[int, ...]) -> None:
        super().__init__()
        if not periods:
            raise ValueError("At least one discriminator period is required.")
        self.discriminators = nn.ModuleList(
            PeriodDiscriminator(period) for period in periods
        )

    def forward(
        self,
        real: Tensor,
        generated: Tensor,
    ) -> tuple[list[Tensor], list[Tensor], list[list[Tensor]], list[list[Tensor]]]:
        if real.shape != generated.shape:
            raise ValueError("Real and generated waveforms must share a shape.")
        real_scores, generated_scores = [], []
        real_features, generated_features = [], []
        for discriminator in self.discriminators:
            score, features = discriminator(real)
            real_scores.append(score)
            real_features.append(features)
            score, features = discriminator(generated)
            generated_scores.append(score)
            generated_features.append(features)
        return real_scores, generated_scores, real_features, generated_features


class ScaleDiscriminator(nn.Module):
    """Discriminate one average-pooled waveform scale."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Conv1d(in_channel, out_channel, kernel, stride=stride, padding=padding)
            for in_channel, out_channel, kernel, stride, padding in (
                (1, 128, 15, 1, 7),
                (128, 128, 41, 2, 20),
                (128, 256, 41, 2, 20),
                (256, 512, 41, 2, 20),
                (512, 1024, 41, 2, 20),
                (1024, 1024, 5, 1, 2),
            )
        )
        self.output_layer = nn.Conv1d(1024, 1, 3, 1, 1)

    def forward(self, waveform: Tensor) -> tuple[Tensor, list[Tensor]]:
        if waveform.ndim != 3 or waveform.shape[1] != 1:
            raise ValueError("Scale discriminator expects [batch, 1, samples] input.")
        hidden = waveform
        features: list[Tensor] = []
        for layer in self.layers:
            hidden = functional.leaky_relu(layer(hidden), 0.1)
            features.append(hidden)
        return self.output_layer(hidden), features


class MultiScaleDiscriminator(nn.Module):
    """HiFi-GAN multi-scale discriminator (raw, half-rate, quarter-rate)."""

    def __init__(self, scales: int = 3) -> None:
        super().__init__()
        if scales <= 0:
            raise ValueError("At least one discriminator scale is required.")
        self.discriminators = nn.ModuleList(ScaleDiscriminator() for _ in range(scales))
        self.pooling = nn.AvgPool1d(kernel_size=4, stride=2, padding=1, count_include_pad=False)

    def forward(
        self,
        real: Tensor,
        generated: Tensor,
    ) -> tuple[list[Tensor], list[Tensor], list[list[Tensor]], list[list[Tensor]]]:
        if real.shape != generated.shape:
            raise ValueError("Real and generated waveforms must share a shape.")
        real_scores, generated_scores = [], []
        real_features, generated_features = [], []
        real_view, generated_view = real, generated
        for index, discriminator in enumerate(self.discriminators):
            if index:
                # Downsampling with average pooling is the published recipe: it
                # keeps the time resolution aligned so the same kernel banks see
                # progressively longer time contexts.
                real_view = self.pooling(real_view)
                generated_view = self.pooling(generated_view)
            score, features = discriminator(real_view)
            real_scores.append(score)
            real_features.append(features)
            score, features = discriminator(generated_view)
            generated_scores.append(score)
            generated_features.append(features)
        return real_scores, generated_scores, real_features, generated_features


class CombinedDiscriminator(nn.Module):
    """Period and scale discriminators behind the GANLoss interface.

    HiFi-GAN V1 trains with both; the period discriminator alone leaves the
    multi-scale spectral structure unsupervised, which shows up as buzz at high
    frequencies.  Scores and feature maps are the plain concatenation of both
    families, and every list has the same length, which ``GANLoss`` requires.
    """

    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11), scales: int = 3) -> None:
        super().__init__()
        self.period = MultiPeriodDiscriminator(periods)
        self.scale = MultiScaleDiscriminator(scales)

    def forward(
        self,
        real: Tensor,
        generated: Tensor,
    ) -> tuple[list[Tensor], list[Tensor], list[list[Tensor]], list[list[Tensor]]]:
        real_period, gen_period, real_period_features, gen_period_features = self.period(
            real, generated
        )
        # The period discriminator wants [B, N, 1]; the scale one wants [B, 1, N].
        if real.shape[-1] != 1:
            raise ValueError("CombinedDiscriminator expects [batch, samples, 1] input.")
        real_scale, gen_scale, real_scale_features, gen_scale_features = self.scale(
            real.transpose(1, 2), generated.transpose(1, 2)
        )
        return (
            real_period + real_scale,
            gen_period + gen_scale,
            real_period_features + real_scale_features,
            gen_period_features + gen_scale_features,
        )


@dataclass(frozen=True, slots=True)
class GANLoss:
    """Adversarial plus feature-matching loss for HiFi-GAN training."""

    feature_matching_weight: float = 2.0

    def discriminator(
        self,
        real_scores: list[Tensor],
        generated_scores: list[Tensor],
    ) -> Tensor:
        losses = [
            torch.mean((real_score - 1.0) ** 2)
            + torch.mean(generated_score**2)
            for real_score, generated_score in zip(real_scores, generated_scores)
        ]
        return torch.stack(losses).mean()

    def generator(
        self,
        generated_scores: list[Tensor],
        real_features: list[list[Tensor]],
        generated_features: list[list[Tensor]],
    ) -> Tensor:
        adversarial = torch.stack(
            [torch.mean((score - 1.0) ** 2) for score in generated_scores]
        ).mean()
        feature_losses = []
        for real_maps, generated_maps in zip(real_features, generated_features):
            for real_map, generated_map in zip(real_maps, generated_maps):
                # Feature matching trains the generator: the real maps are the
                # fixed reference, and gradients must flow into generated maps.
                feature_losses.append(
                    torch.mean(torch.abs(real_map.detach() - generated_map))
                )
        feature = torch.stack(feature_losses).mean()
        return adversarial + self.feature_matching_weight * feature
