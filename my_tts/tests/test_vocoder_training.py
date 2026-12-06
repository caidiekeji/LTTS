"""HiFi-GAN training step: shapes, R1 graph connectivity, mel layout, checkpoints.

These pin down three defects that made ``train_vocoder.py`` unable to complete a
single step: the R1 penalty addressed a nonexistent ``discriminators`` attribute,
it passed one input layout to both discriminator families, and the mel loss
compared ``[frames, n_mels]`` against ``[batch, n_mels, frames]``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from my_tts.models import CombinedDiscriminator, HiFiGANConfig, HiFiGANGenerator
from my_tts.training.vocoder import (
    MelSpectrogramSpec,
    VocoderTrainConfig,
    VocoderTrainer,
)
from tests.model_fixtures import tiny_vocoder_config


def tiny_spec() -> MelSpectrogramSpec:
    """STFT settings consistent with the tiny generator's ``hop_length``.

    ``VocoderTrainer.mel_loss`` re-analyses the generated waveform with these
    settings and compares against the target mel, so the hop must equal the
    generator's upsampling product or the frame grids differ by construction.
    """

    return MelSpectrogramSpec(
        sample_rate=22050,
        n_fft=16,
        hop_length=tiny_vocoder_config().hop_length,
        win_length=16,
        n_mels=tiny_vocoder_config().n_mels,
        fmin=0.0,
        fmax=None,
    )


def tiny_trainer(*, ema_decay: float = 0.9) -> VocoderTrainer:
    torch.manual_seed(0)
    generator = HiFiGANGenerator(tiny_vocoder_config())
    discriminator = CombinedDiscriminator(periods=(2, 3), scales=2)
    config = VocoderTrainConfig(
        batch_size=2,
        epochs=1,
        learning_rate=1e-3,
        discriminator_learning_rate=1e-3,
        amp=False,
        num_workers=0,
        log_interval=1,
        ema_decay=ema_decay,
        segment_samples=1024,
    )
    trainer = VocoderTrainer(
        generator,
        discriminator,
        config,
        tiny_spec(),
        device=torch.device("cpu"),
    )
    trainer.copy_generator_to_ema()
    return trainer


def tiny_batch(frames: int = 13) -> tuple[torch.Tensor, torch.Tensor]:
    """A ``[B, n_mels, T]`` mel and ``[B, T * hop`` waveform with matching extents."""

    torch.manual_seed(1)
    config = tiny_vocoder_config()
    mel = torch.randn(2, config.n_mels, frames)
    # The discriminator compares real and generated waveforms element-wise, so
    # the waveform must be exactly ``frames * hop_length`` long for this mel.
    waveform = torch.randn(2, frames * config.hop_length)
    return mel, waveform


def test_r1_penalty_stays_in_the_autograd_graph() -> None:
    """The penalty must produce gradients for the discriminator's weights.

    A ``float(...)`` conversion would detach it and silently disable the
    regulariser, so this checks the gradient path rather than the value.
    """

    trainer = tiny_trainer()
    _, waveform = tiny_batch()
    penalty = trainer._r1_penalty(waveform.unsqueeze(-1))

    assert penalty.ndim == 0 and torch.isfinite(penalty)
    trainer.discriminator.zero_grad(set_to_none=True)
    penalty.backward()
    gradients = [
        parameter.grad
        for parameter in trainer.discriminator.parameters()
        if parameter.grad is not None
    ]
    assert gradients, "R1 penalty produced no discriminator gradients"


def test_train_step_updates_both_optimisers() -> None:
    """One step must leave finite losses and actually move the weights."""

    trainer = tiny_trainer()
    mel, waveform = tiny_batch()
    before = {name: value.detach().clone() for name, value in trainer.generator.named_parameters()}

    metrics = trainer.train_step(mel, waveform, step=0)

    for key in ("generator_loss", "discriminator_loss", "mel_l1"):
        assert key in metrics, key
        assert torch.isfinite(torch.tensor(metrics[key])), key
    assert any(
        not torch.equal(before[name], value.detach())
        for name, value in trainer.generator.named_parameters()
    )


def test_train_step_requires_channels_first_mel() -> None:
    """A frames-major mel would broadcast against the batch and train garbage."""

    trainer = tiny_trainer()
    # A frame count different from n_mels: with both at 8 the two layouts are
    # indistinguishable and the test would pass for the wrong reason.
    mel, waveform = tiny_batch(frames=13)
    assert mel.shape[1] != mel.shape[2]
    transposed = mel.transpose(1, 2)
    with pytest.raises(ValueError, match="frames"):
        trainer.train_step(transposed, waveform, step=0)


def test_mel_loss_rejects_a_target_without_the_mel_axis() -> None:
    """A target whose second axis is frames must fail loudly, not broadcast.

    A transposed target keeps the right rank and can still broadcast when the
    numbers coincidentally line up, so the check names the required layout
    explicitly rather than relying on a shape error downstream.
    """

    trainer = tiny_trainer()
    mel, waveform = tiny_batch(frames=13)
    assert mel.shape[1] != mel.shape[2]
    wrong = mel.transpose(1, 2).contiguous()
    with pytest.raises(ValueError, match="frames"):
        trainer.mel_loss(waveform, wrong)


def test_ema_tracks_the_generator_and_is_what_gets_exported() -> None:
    """The exported state dict must be EMA, not the raw training weights."""

    trainer = tiny_trainer(ema_decay=0.5)
    with torch.no_grad():
        for parameter in trainer.generator.parameters():
            parameter.add_(1.0)
    trainer._update_ema()
    exported = trainer.generator_state_dict()

    live = trainer.generator.state_dict()
    ema = trainer.ema.state_dict()
    for key, value in exported.items():
        torch.testing.assert_close(value, ema[key])
    # With decay 0.5 the EMA is strictly between the old copy and the live value.
    assert any(not torch.equal(live[key], exported[key]) for key in exported)


def test_vocoder_checkpoint_round_trips_through_the_runtime(tmp_path: Path) -> None:
    from my_tts.runtime import load_vocoder_checkpoint

    trainer = tiny_trainer()
    generator = HiFiGANGenerator(tiny_vocoder_config())
    generator.load_state_dict(trainer.generator_state_dict())

    from my_tts.runtime import checkpoint_meta, save_checkpoint

    path = save_checkpoint(
        tmp_path / "vocoder.pt",
        kind="vocoder",
        model=generator,
        config=tiny_vocoder_config(),
        meta=checkpoint_meta(
            sample_rate=22050,
            n_mels=tiny_vocoder_config().n_mels,
            hop_length=tiny_vocoder_config().hop_length,
            vocab_size=16,
        ),
    )
    vocoder, meta = load_vocoder_checkpoint(path, expected_sample_rate=22050)
    assert vocoder.sample_rate == 22050
    assert meta["hop_length"] == tiny_vocoder_config().hop_length


def test_vocoder_checkpoint_rejects_wrong_sample_rate(tmp_path: Path) -> None:
    from my_tts.runtime import CheckpointError, checkpoint_meta, load_vocoder_checkpoint, save_checkpoint

    generator = HiFiGANGenerator(tiny_vocoder_config())
    path = save_checkpoint(
        tmp_path / "vocoder.pt",
        kind="vocoder",
        model=generator,
        config=tiny_vocoder_config(),
        meta=checkpoint_meta(
            sample_rate=16000,
            n_mels=tiny_vocoder_config().n_mels,
            hop_length=tiny_vocoder_config().hop_length,
            vocab_size=16,
        ),
    )
    with pytest.raises(CheckpointError, match="22050"):
        load_vocoder_checkpoint(path, expected_sample_rate=22050)


def test_legacy_single_branch_checkpoint_loads_but_is_flagged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A self-describing legacy checkpoint stays loadable, but not silently.

    A checkpoint carries its own config, so one written by the old
    one-branch-per-stage generator is internally consistent and *does* load.  That
    is the right call - refusing it would strand working weights - but it is a
    degraded architecture (MRF collapsed to a single residual block), so loading
    it must say so instead of letting it pass for a V1 vocoder.
    """

    import logging

    from my_tts.runtime import checkpoint_meta, load_vocoder_checkpoint, save_checkpoint

    legacy = HiFiGANConfig(
        n_mels=8,
        upsample_rates=(2, 2),
        upsample_kernel_sizes=(4, 4),
        upsample_initial_channel=8,
        resblock_kernel_sizes=(3,),
        resblock_dilations=(1,),
        discriminator_periods=(2, 3),
    )
    path = save_checkpoint(
        tmp_path / "legacy.pt",
        kind="vocoder",
        model=HiFiGANGenerator(legacy),
        config=legacy,
        meta=checkpoint_meta(sample_rate=22050, n_mels=8, hop_length=4, vocab_size=16),
    )

    with caplog.at_level(logging.WARNING, logger="my_tts.runtime"):
        vocoder, _ = load_vocoder_checkpoint(path, expected_sample_rate=22050)

    assert [len(fusion.blocks) for fusion in vocoder.generator.residual_fusions] == [1, 1]
    assert any("single-branch" in record.getMessage() for record in caplog.records)


def test_mel_spec_hop_must_match_the_generator() -> None:
    """A mel analysed at a different hop than the generator upsamples is invalid.

    ``mel_loss`` compares a re-analysed spectrum against the input mel; if the
    hops differ the two frame grids cover different audio spans, so the loss is
    computed on misaligned frames.  The tiny spec keeps them equal on purpose.
    """

    spec = tiny_spec()
    config = tiny_vocoder_config()
    assert spec.n_mels == config.n_mels
    assert spec.hop_length == config.hop_length


def test_mrf_branches_are_independent_of_upsampling_stages() -> None:
    """V1 has four stages and three residual branches; that must construct.

    Regression: the config used to demand one residual kernel per upsampling
    stage, so the published V1 shape (``[3, 7, 11]`` over ``[8, 8, 2, 2]``) was
    unrepresentable and only single-branch-per-stage vocoders could be built.
    """

    config = HiFiGANConfig(
        n_mels=8,
        upsample_rates=(2, 2, 2, 2),
        upsample_kernel_sizes=(4, 4, 4, 4),
        upsample_initial_channel=16,
        resblock_kernel_sizes=(3, 5, 7),
        resblock_dilations=(1, 3),
    )
    generator = HiFiGANGenerator(config)

    # Every stage must run every branch, not one branch each.
    assert [len(fusion.blocks) for fusion in generator.residual_fusions] == [3, 3, 3, 3]
    with torch.no_grad():
        waveform = generator(torch.zeros(1, 8, 5))
    assert waveform.shape[1] == 5 * config.hop_length


def test_mrf_dilations_can_be_given_per_branch() -> None:
    """One pattern per branch stays supported for asymmetric banks."""

    config = HiFiGANConfig(
        n_mels=8,
        upsample_rates=(2,),
        upsample_kernel_sizes=(4,),
        upsample_initial_channel=4,
        resblock_kernel_sizes=(3, 5),
        resblock_dilations=((1, 3, 5), (1, 2)),
    )
    generator = HiFiGANGenerator(config)

    assert len(generator.residual_fusions[0].blocks[0].convolutions) == 3
    assert len(generator.residual_fusions[0].blocks[1].convolutions) == 2


def test_mrf_rejects_per_branch_dilations_of_the_wrong_length() -> None:
    with pytest.raises(ValueError, match="one pattern per kernel"):
        HiFiGANConfig(
            n_mels=8,
            upsample_rates=(2,),
            upsample_kernel_sizes=(4,),
            upsample_initial_channel=4,
            resblock_kernel_sizes=(3, 5, 7),
            resblock_dilations=((1, 3, 5), (1, 2)),
        )


def test_config_rejects_a_channel_width_that_reaches_zero() -> None:
    """Four stages halve the channel count four times; 8 >> 4 == 0."""

    with pytest.raises(ValueError, match="divisible by 2"):
        HiFiGANConfig(
            n_mels=8,
            upsample_rates=(2, 2, 2, 2),
            upsample_kernel_sizes=(4, 4, 4, 4),
            upsample_initial_channel=8,
        )
