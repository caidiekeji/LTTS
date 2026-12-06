"""Chunked HiFi-GAN vocoding with exact, reset-safe sample accounting."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
import torch
from numpy.typing import NDArray

from my_tts.interfaces import FloatArray, StreamingVocoder
from my_tts.models.hifigan import HiFiGANConfig, HiFiGANGenerator


def _smooth_fade(samples: int) -> NDArray[np.float32]:
    """Smoothstep ramp over ``samples`` points, strictly inside ``(0, 1)``."""

    alpha = np.linspace(0.0, 1.0, samples + 2, dtype=np.float32)[1:-1]
    return (alpha * alpha * (3.0 - 2.0 * alpha)).astype(np.float32, copy=False)


def blend_overlap(
    previous: FloatArray,
    current: FloatArray,
    overlap_samples: int,
) -> FloatArray:
    """Concatenate two chunks whose last/first ``overlap_samples`` coincide.

    The caller is the only party that knows the chunks shared mel frames.  Both
    waveforms then describe the same audio region, so a smoothstep convex blend
    removes the seam without changing length: the output is
    ``len(previous) + len(current) - overlap_samples`` samples.
    """

    if overlap_samples <= 0:
        return np.concatenate([previous, current], axis=0).astype(np.float32, copy=False)
    if overlap_samples > previous.size or overlap_samples > current.size:
        raise ValueError("Overlap exceeds the available chunk samples.")
    weight = _smooth_fade(overlap_samples)
    head = (
        previous[-overlap_samples:] * (1.0 - weight)
        + current[:overlap_samples] * weight
    )
    middle = previous[:-overlap_samples]
    tail = current[overlap_samples:]
    return np.concatenate([middle, head, tail], axis=0).astype(np.float32, copy=False)


class StreamingHiFiGANVocoder(StreamingVocoder):
    """Run one HiFi-GAN generator over ordered mel chunks.

    Boundary strategy
    -----------------
    * **Left context.** Every chunk is vocoded together with the previous
      chunk's trailing mel frames (zeros before the first chunk).  Leading
      context output is discarded, so each chunk carries only its own frames but
      is still shaped by real acoustic history.
    * **Zero buffering.** One input chunk produces exactly ``frames *
      hop_length`` samples, immediately.  The vocoder cannot know whether the
      caller repeated frames between chunks, so it must not guess: holding a tail
      "just in case" would duplicate audio for disjoint chunks, and dropping one
      loses audio for overlapping chunks.
    * **Overlap smoothing** therefore belongs to the caller that created the
      overlap, which knows the exact shared frame region.  Use
      :func:`blend_overlap` for that step.

    All buffers are request-local and cleared by :meth:`reset`.
    """

    # Bounds waveform values so blending cannot create bit-depth overs.
    _OUTPUT_SAMPLE_LIMIT = 0.99

    def __init__(
        self,
        generator: HiFiGANGenerator,
        *,
        sample_rate: int = 22050,
        context_frames: int = 8,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive.")
        if context_frames < 0:
            raise ValueError("context_frames cannot be negative.")
        self._generator = generator
        self._config: HiFiGANConfig = generator.config
        self._sample_rate = sample_rate
        # Two frames cover the generator's widest stride/padding boundary and
        # are the minimum zero-padded left context for offline/stream parity.
        self._context_frames = max(context_frames, 2)
        # The generator is bounded by tanh, like the AMP training forward, so
        # blending stays inside the PCM16 range.  ``output_limit`` is a generator
        # buffer, so it follows the generator across devices.
        with torch.no_grad():
            self._generator.output_limit.fill_(self._OUTPUT_SAMPLE_LIMIT)
        self.reset()

    def to(self, device: torch.device | str) -> "StreamingHiFiGANVocoder":
        """Move the wrapped generator; returns ``self`` for chaining.

        Every worker pipeline shares this one instance, so device placement is a
        runtime-assembly concern rather than a per-pipeline one.
        """

        self._generator.to(device)
        # Retained context belongs to the old device and would fail the next cat().
        self.reset()
        return self

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def hop_length(self) -> int:
        return self._config.hop_length

    @property
    def generator(self) -> HiFiGANGenerator:
        """Expose the wrapped generator for device placement and ONNX export."""

        return self._generator

    def reset(self) -> None:
        self._context_mel: torch.Tensor | None = None

    def infer(self, mel_spectrogram: FloatArray) -> FloatArray:
        """Vocode a complete mel spectrogram; shares weights with ``stream``.

        The generator is "valid" per stage, so the offline path pads its left
        edge with ``context_frames`` zero frames and discards exactly those
        frames' worth of samples.  Output length is therefore ``frames *
        hop_length`` for any input length, matching the streaming path.
        """

        mel = self._to_tensor(mel_spectrogram)
        frames = int(mel.shape[1])
        padded = torch.nn.functional.pad(mel.unsqueeze(0), (self._context_frames, 0))
        with torch.inference_mode():
            waveform = self._generator(padded)[0]
        waveform = waveform[self._context_frames * self.hop_length :]
        if waveform.numel() != frames * self.hop_length:
            raise RuntimeError(
                "Generator output does not match frames * hop_length; "
                "the vocoder contract would lose audio."
            )
        return waveform.numpy().copy()

    def stream(self, mel_chunks: Iterable[FloatArray]) -> Iterator[FloatArray]:
        """Yield exactly one waveform per chunk, never shorter or longer.

        Total output length is ``sum(chunk frames) * hop_length``.  If chunks
        overlap, the caller removes the duplicated region with
        :func:`blend_overlap`; this class never withholds samples.
        """

        self.reset()
        for chunk in mel_chunks:
            mel = self._to_tensor(chunk)
            waveform = self._vocode_chunk(mel)
            if waveform.size:
                yield waveform

    def _vocode_chunk(self, mel: torch.Tensor) -> np.ndarray:
        frames = int(mel.shape[1])
        if self._context_mel is None:
            context = torch.zeros(
                (*mel.shape[:-1], self._context_frames),
                dtype=mel.dtype,
                device=mel.device,
            )
        else:
            context = self._context_mel[..., -self._context_frames :]
        combined = torch.cat([context, mel], dim=-1)

        with torch.inference_mode():
            waveform = self._generator(combined.unsqueeze(0))[0]
        waveform = waveform[self._context_frames * self.hop_length :]
        if waveform.numel() != frames * self.hop_length:
            raise RuntimeError(
                "Generator output does not match frames * hop_length; "
                "the streaming contract would lose audio."
            )
        if self._context_frames:
            self._context_mel = combined[..., -self._context_frames :].detach()
        return waveform.numpy().copy()

    def _to_tensor(self, mel_spectrogram: FloatArray) -> torch.Tensor:
        mel = np.asarray(mel_spectrogram, dtype=np.float32)
        if mel.ndim != 2:
            raise ValueError("Streaming vocoder expects [n_mels, frames] mel.")
        if mel.shape[0] != self._config.n_mels:
            raise ValueError(
                f"Expected {self._config.n_mels} mel bins, got {mel.shape[0]}."
            )
        if mel.shape[1] == 0:
            raise ValueError("Mel chunk cannot have zero frames.")
        if not np.isfinite(mel).all():
            raise ValueError("Mel chunk contains NaN or infinite values.")
        parameter = next(self._generator.parameters())
        return torch.from_numpy(mel).to(device=parameter.device, dtype=parameter.dtype)
