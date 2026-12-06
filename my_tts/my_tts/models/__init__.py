"""FastSpeech2 and HiFi-GAN model implementations."""

from my_tts.models.fastspeech2 import (
    AcousticPrediction,
    FastSpeech2,
    FastSpeech2Config,
)
from my_tts.models.hifigan import (
    CombinedDiscriminator,
    GANLoss,
    HiFiGANConfig,
    HiFiGANGenerator,
    MultiPeriodDiscriminator,
    MultiScaleDiscriminator,
    PeriodDiscriminator,
    ScaleDiscriminator,
)
from my_tts.models.modules import SelfAttention
from my_tts.models.streaming_vocoder import StreamingHiFiGANVocoder, blend_overlap

__all__ = [
    "AcousticPrediction",
    "CombinedDiscriminator",
    "FastSpeech2",
    "FastSpeech2Config",
    "GANLoss",
    "HiFiGANConfig",
    "HiFiGANGenerator",
    "MultiPeriodDiscriminator",
    "MultiScaleDiscriminator",
    "PeriodDiscriminator",
    "ScaleDiscriminator",
    "SelfAttention",
    "StreamingHiFiGANVocoder",
    "blend_overlap",
]
