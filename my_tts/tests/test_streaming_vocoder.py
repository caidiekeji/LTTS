"""HiFi-GAN and streaming-boundary tests (structure, continuity, reset)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from my_tts.models import (
    HiFiGANConfig,
    HiFiGANGenerator,
    StreamingHiFiGANVocoder,
    blend_overlap,
)
from tests.model_fixtures import tiny_vocoder_config


def make_vocoder() -> StreamingHiFiGANVocoder:
    torch.manual_seed(0)
    generator = HiFiGANGenerator(tiny_vocoder_config()).eval()
    return StreamingHiFiGANVocoder(generator, context_frames=4)


def mel(frames: int, seed: int = 0) -> np.ndarray:
    generator = np.random.default_rng(seed)
    return generator.normal(size=(8, frames)).astype(np.float32)


def overlapping_chunks(mel_spectrogram: np.ndarray, chunk: int, overlap: int):
    """Split one spectrogram into chunks sharing ``overlap`` frames.

    The final chunk only contains frames that are still new, so it may be
    shorter than ``overlap``; that is exactly the short-tail case that used to
    lose samples.
    """

    frames = mel_spectrogram.shape[1]
    if overlap >= chunk:
        raise ValueError("overlap must be shorter than chunk.")
    step = chunk - overlap
    start = 0
    is_first = True
    while start < frames:
        new_frames = min(step, frames - start)
        begin = start if is_first else start - overlap
        yield mel_spectrogram[:, begin : start + new_frames]
        start += new_frames
        is_first = False


def test_offline_output_length_matches_hop_length() -> None:
    vocoder = make_vocoder()

    waveform = vocoder.infer(mel(12))

    assert waveform.shape == (12 * vocoder.hop_length,)
    assert waveform.dtype == np.float32
    assert np.abs(waveform).max() <= 0.99


def test_stream_emits_exactly_one_block_per_chunk() -> None:
    vocoder = make_vocoder()
    chunks = [mel(4, 1), mel(4, 2), mel(3, 3)]

    outputs = list(vocoder.stream(chunks))

    # Every chunk is vocoded once and released immediately: 11 frames total,
    # with no withheld tail that could be dropped later.
    assert [len(item) for item in outputs] == [
        4 * vocoder.hop_length,
        4 * vocoder.hop_length,
        3 * vocoder.hop_length,
    ]
    assert sum(len(item) for item in outputs) == 11 * vocoder.hop_length


def test_stream_total_length_is_exact_for_short_final_chunk() -> None:
    for frames in (1, 2, 3, 5, 7, 13):
        vocoder = make_vocoder()
        for chunk in (2, 4, 8):
            source = mel(frames, chunk + frames)
            outputs = list(vocoder.stream(overlapping_chunks(source, chunk=chunk, overlap=1)))
            # Raw stream length counts repeated frames; the caller drops them by
            # blending, and nothing extra may be lost in the process.
            expected = sum(item.shape[1] for item in overlapping_chunks(source, chunk=chunk, overlap=1))
            assert sum(len(item) for item in outputs) == expected * vocoder.hop_length


def test_blend_overlap_removes_shared_frames_without_losing_audio() -> None:
    vocoder = make_vocoder()
    source = mel(18, 5)
    chunks = list(overlapping_chunks(source, chunk=8, overlap=4))

    outputs = list(vocoder.stream(chunks))
    overlap_samples = 4 * vocoder.hop_length

    # Concatenating raw blocks reproduces every frame; blending the shared
    # region then removes exactly one copy of those frames.
    raw = np.concatenate(outputs)
    assert raw.size == sum(item.shape[1] for item in chunks) * vocoder.hop_length

    fused = outputs[0]
    for piece in outputs[1:]:
        fused = blend_overlap(fused, piece, overlap_samples)
    assert fused.size == source.shape[1] * vocoder.hop_length
    assert np.isfinite(fused).all()
    assert np.abs(fused).max() <= 1.0


def test_blend_overlap_rejects_oversized_overlap() -> None:
    with pytest.raises(ValueError, match="Overlap"):
        blend_overlap(np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32), 8)


def test_stream_reset_makes_output_reproducible() -> None:
    vocoder = make_vocoder()
    chunks = [mel(4, 1), mel(4, 2)]

    first = np.concatenate(list(vocoder.stream(chunks)))
    vocoder.reset()
    second = np.concatenate(list(vocoder.stream(chunks)))

    np.testing.assert_array_equal(first, second)


def test_new_stream_does_not_reuse_previous_context() -> None:
    vocoder = make_vocoder()
    _ = list(vocoder.stream([mel(4, 1)]))
    # stream() resets implicitly; the first chunk of a new utterance must be
    # identical to a fresh vocoder's first chunk.
    second_utterance = list(vocoder.stream([mel(4, 1)]))[0]
    fresh = list(make_vocoder().stream([mel(4, 1)]))[0]

    np.testing.assert_array_equal(second_utterance, fresh)


def test_wrong_mel_dimension_is_rejected() -> None:
    vocoder = make_vocoder()

    with pytest.raises(ValueError, match="mel bins"):
        vocoder.infer(np.zeros((7, 10), dtype=np.float32))


def test_generator_exact_length_for_every_stage_rate() -> None:
    """``frames * hop_length`` must hold at the generator level, not just the wrapper.

    The wrapper used to hide a generator that produced ~half the expected
    samples, because its hop came from the config rather than the real output.
    """

    for rates, kernels, channels in (
        ((2, 2), (4, 4), 8),
        ((4, 2), (8, 4), 8),
        ((8, 8, 2, 2), (16, 16, 4, 4), 64),
    ):
        torch.manual_seed(0)
        config = HiFiGANConfig(
            n_mels=8,
            upsample_rates=rates,
            upsample_kernel_sizes=kernels,
            upsample_initial_channel=channels,
            resblock_kernel_sizes=(3, 5, 7),
            resblock_dilations=(1, 1),
            discriminator_periods=(2, 3),
        )
        generator = HiFiGANGenerator(config).eval()
        for frames in (1, 2, 5, 20):
            with torch.no_grad():
                waveform = generator(torch.zeros(1, 8, frames))
            assert waveform.shape[1] == frames * config.hop_length


def test_stream_packets_reproduce_the_offline_waveform_length() -> None:
    """Chunked streaming must total exactly the offline sample count, and its
    samples must converge on the offline waveform as the shared context grows.

    The generator is a finite-context network: samples near a chunk edge are
    computed from truncated context, so chunked output can only approach the
    offline result as the overlap region grows.  This test pins that behaviour
    instead of a single magic tolerance - length must be exact at every overlap,
    and the maximum deviation must shrink monotonically as the overlap widens.
    A regression that breaks seam blending shows up as a length mismatch or as a
    deviation that does not improve.
    """

    vocoder = make_vocoder()
    source = mel(37, 11)
    offline = vocoder.infer(source)

    deviations: list[float] = []
    for chunk, overlap in ((8, 4), (16, 8), (24, 12)):
        fused = np.concatenate(
            list(
                _blended_blocks(
                    vocoder,
                    overlapping_chunks(source, chunk=chunk, overlap=overlap),
                    overlap_frames=overlap,
                )
            )
        )
        # Exact length is the streaming sample contract and must never depend on
        # how much context is shared.
        assert fused.size == offline.size
        deviations.append(float(np.abs(fused - offline).max()))

    # More shared context must not make the result worse.
    assert deviations[0] > deviations[1] > deviations[2]
    # With a wide enough overlap the two paths agree closely; the gap is edge
    # context, not a logic difference between streaming and offline inference.
    assert deviations[-1] < 0.1
    assert float(np.abs(offline).max()) > 0.0


def _blended_blocks(vocoder, chunks, overlap_frames: int = 4):
    """Blend consecutive blocks the way the streaming service does."""

    overlap = overlap_frames * vocoder.hop_length
    buffered = None
    for chunk in chunks:
        waveform = vocoder.infer(chunk)
        if buffered is None:
            buffered = waveform
            continue
        buffered = blend_overlap(buffered, waveform, overlap)
        yield buffered[:-overlap]
        buffered = buffered[-overlap:]
    if buffered is not None:
        yield buffered
