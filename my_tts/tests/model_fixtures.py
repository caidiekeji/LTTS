"""Small, architecture-faithful model configurations for fast tests."""

from my_tts.models import FastSpeech2Config, HiFiGANConfig


def tiny_acoustic_config() -> FastSpeech2Config:
    return FastSpeech2Config(
        vocab_size=16,
        n_mels=8,
        d_model=16,
        d_ff=32,
        n_heads=2,
        encoder_layers=1,
        decoder_layers=1,
        kernel_size=3,
        duration_layers=1,
        variance_layers=1,
        dropout=0.0,
    )


def tiny_vocoder_config() -> HiFiGANConfig:
    return HiFiGANConfig(
        n_mels=8,
        upsample_rates=(2, 2),
        upsample_kernel_sizes=(4, 4),
        upsample_initial_channel=8,
        # Three MRF branches over two upsampling stages, mirroring V1's shape
        # (branch count and stage count are independent).  Keeping them *unequal*
        # here is the point: a regression that re-binds one branch per stage
        # raises immediately instead of silently weakening the vocoder.
        resblock_kernel_sizes=(3, 3, 3),
        resblock_dilations=(1, 1),
        discriminator_periods=(2, 3),
    )


def tiny_acoustic_hparams() -> dict[str, object]:
    return {
        "vocab_size": 16,
        "n_mels": 8,
        "d_model": 16,
        "d_ff": 32,
        "n_heads": 2,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "kernel_size": 3,
        "duration_layers": 1,
        "variance_layers": 1,
        "dropout": 0.0,
    }


def tiny_vocoder_hparams() -> dict[str, object]:
    return {
        "n_mels": 8,
        "upsample_rates": (2, 2),
        "upsample_kernel_sizes": (4, 4),
        "upsample_initial_channel": 8,
        "resblock_kernel_sizes": (3, 3, 3),
        "resblock_dilations": (1, 1),
        "discriminator_periods": (2, 3),
    }
