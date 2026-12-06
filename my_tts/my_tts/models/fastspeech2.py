"""Bilingual FastSpeech2 acoustic model with explicit language embeddings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from my_tts.interfaces import AcousticModel, FrontendOutput, Language
from my_tts.models.modules import (
    ConvNormStack,
    PreLNTransformerLayer,
    SinusoidalPositionEncoding,
)


@dataclass(frozen=True, slots=True)
class FastSpeech2Config:
    vocab_size: int = 200
    n_languages: int = 3
    n_mels: int = 80
    d_model: int = 256
    d_ff: int = 1024
    n_heads: int = 4
    encoder_layers: int = 4
    decoder_layers: int = 4
    kernel_size: int = 9
    duration_layers: int = 2
    variance_layers: int = 2
    dropout: float = 0.1
    speaker_embedding_dim: int = 0

    def __post_init__(self) -> None:
        if self.n_languages != len(Language):
            raise ValueError("n_languages must match the ZH/EN/BOUNDARY schema.")
        if self.vocab_size <= 0 or self.n_mels <= 0:
            raise ValueError("Vocabulary and mel dimensions must be positive.")
        if self.d_model % 2 or self.d_model % self.n_heads:
            raise ValueError("d_model must be even and divisible by n_heads.")
        if self.encoder_layers <= 0 or self.decoder_layers <= 0:
            raise ValueError("Encoder and decoder require at least one layer.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.speaker_embedding_dim < 0:
            raise ValueError("speaker_embedding_dim cannot be negative.")


@dataclass(frozen=True, slots=True)
class AcousticPrediction:
    mel: Tensor
    duration_prediction: Tensor
    pitch_prediction: Tensor
    energy_prediction: Tensor
    encoder_outputs: Tensor
    phoneme_mask: Tensor
    frame_mask: Tensor
    # Integer durations actually used by the length regulator.  Validation uses
    # them to project phoneme-level variance predictions back onto mel frames.
    durations: Tensor | None = None


class FastSpeech2(nn.Module, AcousticModel):
    """Non-autoregressive bilingual acoustic model.

    ``infer`` is the production streaming contract; ``forward`` exposes all
    training targets and predictions so the trainer can apply masked losses.
    """

    def __init__(self, config: FastSpeech2Config) -> None:
        super().__init__()
        self.config = config
        self.phoneme_embedding = nn.Embedding(config.vocab_size, config.d_model)
        # Language and phoneme embeddings are summed, so switching language does
        # not change sequence length; boundary markers occupy real positions.
        self.language_embedding = nn.Embedding(config.n_languages, config.d_model)
        self.speaker_embedding = (
            nn.Embedding(config.speaker_embedding_dim, config.d_model)
            if config.speaker_embedding_dim
            else None
        )
        self.position_encoding = SinusoidalPositionEncoding(config.d_model)
        self.input_dropout = nn.Dropout(config.dropout)

        self.encoder = nn.ModuleList(
            PreLNTransformerLayer(
                config.d_model,
                config.n_heads,
                config.d_ff,
                config.kernel_size,
                config.dropout,
            )
            for _ in range(config.encoder_layers)
        )
        self.duration_adaptor = ConvNormStack(
            config.d_model,
            config.kernel_size,
            config.duration_layers,
            config.dropout,
        )
        self.duration_projection = nn.Linear(config.d_model, 1)
        self.pitch_adaptor = ConvNormStack(
            config.d_model,
            config.kernel_size,
            config.variance_layers,
            config.dropout,
        )
        self.pitch_projection = nn.Linear(config.d_model, 1)
        self.energy_adaptor = ConvNormStack(
            config.d_model,
            config.kernel_size,
            config.variance_layers,
            config.dropout,
        )
        self.energy_projection = nn.Linear(config.d_model, 1)
        self.decoder = nn.ModuleList(
            PreLNTransformerLayer(
                config.d_model,
                config.n_heads,
                config.d_ff,
                config.kernel_size,
                config.dropout,
            )
            for _ in range(config.decoder_layers)
        )
        self.mel_projection = nn.Linear(config.d_model, config.n_mels)
        self.postnet = nn.Sequential(
            nn.Conv1d(config.n_mels, config.d_model // 2, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(config.d_model // 2, config.d_model // 2, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(config.d_model // 2, config.n_mels, 5, padding=2),
        )

    def infer(self, inputs: FrontendOutput) -> np.ndarray:
        """Predict a mel spectrogram and return ``[n_mels, frames]``."""

        # inference_mode disables autograd, not dropout.  Always evaluate with
        # deterministic module behaviour and restore the caller's mode afterwards.
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        phoneme_ids = torch.as_tensor(
            np.array(inputs.phoneme_ids, dtype=np.int64, copy=True),
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)
        language_ids = torch.as_tensor(
            np.array(inputs.language_ids, dtype=np.int64, copy=True),
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)
        mask = torch.ones_like(phoneme_ids, dtype=torch.bool)
        try:
            with torch.inference_mode():
                prediction = self.forward(
                    phoneme_ids,
                    language_ids,
                    mask,
                    durations=None,
                    pitch=None,
                    energy=None,
                )
            # A single utterance has no padded frames to trim.
            return prediction.mel[0].transpose(0, 1).float().cpu().numpy()
        finally:
            self.train(was_training)

    def forward(  # type: ignore[override]
        self,
        phoneme_ids: Tensor,
        language_ids: Tensor,
        phoneme_mask: Tensor,
        *,
        durations: Tensor | None = None,
        pitch: Tensor | None = None,
        energy: Tensor | None = None,
        speaker_ids: Tensor | None = None,
        fixed_frames: int | None = None,
    ) -> AcousticPrediction:
        """Run training or inference; supplied targets control teacher forcing.

        When ``durations`` is provided the decoder is aligned with ground-truth
        lengths.  Otherwise durations are predicted and used for expansion.
        Padded frames are always trimmed by ``frame_mask`` so callers receive
        tensors whose valid extent matches each sample's real duration sum.

        ``fixed_frames`` pins the frame width to a constant for one sample, which
        is what gives an exported graph a static output shape: the default path
        reduces over the batch and therefore cannot be traced with a dynamic
        text length.
        """

        if phoneme_ids.ndim != 2:
            raise ValueError("Acoustic inputs must be [batch, phonemes].")
        if phoneme_ids.shape != language_ids.shape or phoneme_ids.shape != phoneme_mask.shape:
            raise ValueError("Phoneme, language and mask tensors must share a shape.")
        mask = phoneme_mask.bool()
        if bool((mask.sum(dim=1) == 0).any()):
            raise ValueError("Every batch item needs at least one valid phoneme.")

        hidden = self._embed(phoneme_ids, language_ids, mask, speaker_ids)
        for layer in self.encoder:
            hidden = layer(hidden, mask)

        if durations is not None:
            # Inference-style adaptor context remains auxiliary; the targets below
            # are predicted from a detached copy of the encoder hidden states.
            # This mirrors FastSpeech2's design where variance losses do not
            # back-propagate into the shared encoder through those predictions.
            detached = hidden.detach()
            duration_prediction = self.duration_projection(
                self.duration_adaptor(detached, mask)
            ).squeeze(-1)
            pitch_prediction = self.pitch_projection(
                self.pitch_adaptor(detached, mask)
            ).squeeze(-1)
            energy_prediction = self.energy_projection(
                self.energy_adaptor(detached, mask)
            ).squeeze(-1)

            used_durations = self._prepare_durations(durations, mask)
            if pitch is None or energy is None:
                raise ValueError("Training requires frame-aligned pitch and energy.")
            frame_lengths = used_durations.sum(dim=1)
            self._validate_frame_targets(frame_lengths, pitch, energy)
            # Phoneme features expand by duration.  Frame-level pitch/energy
            # targets are already aligned to mel frames and are applied directly
            # during teacher forcing.  The output width keeps every valid mel
            # target of the batch, so no target frame is silently discarded.
            max_frames = int(pitch.shape[1])
            phoneme_features = self.length_regulate(hidden, used_durations, max_frames)
            # Teacher forcing keeps frame-aligned ground-truth variance so the
            # decoder learns the same target distribution it sees at inference.
            variance_pitch = pitch
            variance_energy = energy
        else:
            duration_prediction = self.duration_projection(
                self.duration_adaptor(hidden, mask)
            ).squeeze(-1)
            pitch_prediction = self.pitch_projection(
                self.pitch_adaptor(hidden, mask)
            ).squeeze(-1)
            energy_prediction = self.energy_projection(
                self.energy_adaptor(hidden, mask)
            ).squeeze(-1)
            used_durations = self._predict_durations(duration_prediction, mask)
            frame_lengths = used_durations.sum(dim=1)
            if fixed_frames is not None:
                if fixed_frames <= 0:
                    raise ValueError("fixed_frames must be positive.")
                # Truncate rather than pad when an utterance overflows the fixed
                # width; the caller chose the width, so silent padding would be a
                # worse failure than a shorter utterance.
                max_frames: int | Tensor = fixed_frames
                frame_lengths = frame_lengths.clamp(max=fixed_frames)
            else:
                max_frames = int(frame_lengths.max().item())
            phoneme_features = self.length_regulate(hidden, used_durations, max_frames)
            # Variance heads predict per phoneme; the decoder consumes frames, so
            # expand the predictions with the very same durations used above.
            variance_pitch = self.length_regulate(
                pitch_prediction.unsqueeze(-1), used_durations, max_frames
            ).squeeze(-1)
            variance_energy = self.length_regulate(
                energy_prediction.unsqueeze(-1), used_durations, max_frames
            ).squeeze(-1)

        # ``padding.shape[1]`` is a runtime value, so ``arange`` and the mask
        # width follow the tensor rather than the traced frame count.
        frame_positions = torch.arange(
            phoneme_features.shape[1],
            device=used_durations.device,
        ).unsqueeze(0)
        frame_mask = frame_positions < frame_lengths.unsqueeze(1)

        hidden = phoneme_features
        hidden = hidden + variance_pitch.unsqueeze(-1) + variance_energy.unsqueeze(-1)
        for layer in self.decoder:
            hidden = layer(hidden, frame_mask)

        mel = self.mel_projection(hidden)
        mel = mel + self.postnet(mel.transpose(1, 2)).transpose(1, 2)
        mel = mel * frame_mask.unsqueeze(-1)

        return AcousticPrediction(
            mel=mel,
            duration_prediction=duration_prediction,
            pitch_prediction=pitch_prediction,
            energy_prediction=energy_prediction,
            encoder_outputs=hidden,
            phoneme_mask=mask,
            frame_mask=frame_mask,
            durations=used_durations,
        )

    def _embed(
        self,
        phoneme_ids: Tensor,
        language_ids: Tensor,
        mask: Tensor,
        speaker_ids: Tensor | None,
    ) -> Tensor:
        hidden = self.phoneme_embedding(phoneme_ids) + self.language_embedding(language_ids)
        if self.speaker_embedding is not None:
            if speaker_ids is None:
                raise ValueError("speaker_ids are required by this configuration.")
            hidden = hidden + self.speaker_embedding(speaker_ids).unsqueeze(1)
        # Padded phonemes can carry arbitrary IDs; removing their embedding keeps
        # encoder activations independent of padding contents.
        hidden = hidden * mask.unsqueeze(-1).to(hidden.dtype)
        # Re-mask after adding positions: otherwise padded rows carry non-zero
        # position values whose convolution leakage perturbs valid rows.
        hidden = self.input_dropout(
            (hidden + self.position_encoding(hidden.shape[1], hidden.device))
            * mask.unsqueeze(-1).to(hidden.dtype)
        )
        return hidden

    def _predict_durations(self, log_duration: Tensor, mask: Tensor) -> Tensor:
        # Training targets use log1p, so inversion is expm1.  Every valid
        # phoneme receives at least one frame to preserve frame/phoneme mapping.
        # Written as ``exp(x) - 1`` rather than ``torch.expm1``: ONNX has no
        # ``Exp_m1`` op at any supported opset, and exporting the equivalent
        # primitive form keeps the graph portable.
        clamped = log_duration.clamp(max=8.0)
        duration = torch.exp(clamped) - 1.0
        duration = torch.round(duration).clamp(min=1.0)
        return duration.masked_fill(~mask, 0.0).to(torch.long)

    @staticmethod
    def _prepare_durations(durations: Tensor, mask: Tensor) -> Tensor:
        if not torch.is_floating_point(durations):
            used = durations.to(torch.long)
        else:
            used = durations.round().to(torch.long)
        if bool((used < 0).any()):
            raise ValueError("Durations cannot be negative.")
        if bool(((used == 0) & mask).any()):
            raise ValueError("Every valid phoneme needs a positive duration.")
        return used.masked_fill(~mask, 0)

    @staticmethod
    def _validate_frame_targets(
        frame_lengths: Tensor,
        pitch: Tensor,
        energy: Tensor,
    ) -> None:
        if pitch.shape != energy.shape or pitch.ndim != 2:
            raise ValueError("Pitch and energy must share [batch, frames] shape.")
        if int(frame_lengths.max().item()) > pitch.shape[1]:
            raise ValueError("Duration expansion exceeds available frame targets.")
        for index, length in enumerate(frame_lengths.tolist()):
            if int(length) > pitch.shape[1]:
                raise ValueError(f"Batch item {index} exceeds its frame targets.")

    @staticmethod
    def length_regulate(
        inputs: Tensor,
        durations: Tensor,
        target_frames: int | Tensor | None = None,
    ) -> Tensor:
        """Expand ``[B, T, C]`` by integer durations to at least ``[B, frames, C]``.

        FastSpeech2 batches mel targets padded to the maximum duration sum, so
        shorter items are zero-right-padded.  Padded frames are excluded
        downstream by ``frame_mask``; no real frame is ever dropped.

        ``target_frames`` may be a 0-dim integer tensor, which is what an
        exported graph needs: a Python integer is frozen at trace time, so the
        graph would only ever emit the frame count it was exported with.
        """

        if inputs.ndim != 3 or durations.ndim != 2:
            raise ValueError("length_regulate expects [B,T,C] and [B,T].")
        if inputs.shape[:2] != durations.shape:
            raise ValueError("Input and duration batch/time dimensions must match.")
        if bool((durations < 0).any()):
            raise ValueError("Durations cannot be negative.")

        if target_frames is None:
            # Batch-wide maximum keeps every item's real frames.
            target_frames = int(durations.sum(dim=1).max().item())
        if not isinstance(target_frames, Tensor) and target_frames < 1:
            raise ValueError("target_frames must be positive.")

        repeated = _repeat_frames(inputs, durations)
        # ``target_frames`` is a Python integer by the time export runs, so a pad
        # width computed as ``target_frames - keep`` becomes constant arithmetic
        # on a runtime ``keep``: ONNX evaluates it per inference and the block
        # width tracks the request.  The graph then emits exactly
        # ``target_frames`` frames whichever length it is asked about.
        # ``F.pad`` would bake in the traced padding, and a runtime ``keep``
        # cannot be sliced with a Python bound, hence the concat + final slice.
        width = int(target_frames) if not isinstance(target_frames, Tensor) else target_frames
        zero = inputs.new_zeros((int(inputs.shape[0]), width, int(inputs.shape[2])))
        padding = torch.cat([repeated[:, :width], zero], dim=1)[:, :width]

        # The mask width is read back from ``padding`` so it is a graph value at
        # export time.  A Python-sized ``arange`` would be folded into a constant
        # and then fail to broadcast against a shorter runtime frame axis.
        positions = torch.arange(padding.shape[1], device=inputs.device)
        row_lengths = durations.sum(dim=1, keepdim=True)
        keep_mask = positions.unsqueeze(0) < row_lengths
        return padding * keep_mask.unsqueeze(-1).to(padding.dtype)


def _repeat_frames(inputs: Tensor, durations: Tensor) -> Tensor:
    """Repeat ``[B, T, C]`` rows by per-row integer durations along time.

    ``torch.repeat_interleave`` is not used: with a *runtime* repeats vector it
    exports to an ONNX ``Loop`` + ``ConcatFromSequence`` pair, and that graph
    fails for any sequence length other than the traced one ("non concat axis
    dimensions must match").  ``searchsorted`` expresses the same gathering but
    has no ONNX lowering at opset 17.

    For integer durations the owner of output slot ``s`` is the number of
    phonemes whose interval ends at or before ``s``::

        owner[s] = sum_i (s >= cumsum(lengths)[i])

    ``cumsum``, comparison and reduction all lower to ONNX nodes whose shapes
    come from the input, so the exported graph stays dynamic in text length.
    Every extent is taken from a tensor (``durations`` / ``inputs``) rather than
    from a Python ``int``, which the tracer would freeze at export time.
    """

    if inputs.ndim != 3 or durations.ndim != 2:
        raise ValueError("_repeat_frames expects [B,T,C] and [B,T].")
    batch, channels = int(inputs.shape[0]), int(inputs.shape[2])
    flat_lengths = durations.reshape(-1).to(torch.long)
    # Padded phonemes carry duration 0 and own no slot, so the frame total is the
    # duration sum rather than ``time`` per item.  The eager check below is what
    # rejects an all-padding batch; the graph itself simply yields an empty
    # sequence, which never reaches this path because the caller has already
    # validated that every item owns at least one valid phoneme.
    if int(flat_lengths.sum().item()) == 0:
        raise ValueError("Length regulation produced no frames.")
    total = flat_lengths.sum()
    ends = torch.cumsum(flat_lengths, 0)
    slots = torch.arange(total, device=inputs.device)
    owner = (slots.unsqueeze(0) >= ends.unsqueeze(1)).sum(dim=0).clamp_(
        max=flat_lengths.numel() - 1
    )
    # ``-1`` infers the flattened row count from the tensor: ``batch * time`` is
    # a Python product that the tracer would record as a constant.
    flattened = inputs.reshape(-1, channels).index_select(0, owner)
    lengths = durations.sum(dim=1).to(torch.long)
    # Item of each slot = number of items whose block already ended; the offset
    # inside an item follows from its exclusive prefix sum.
    block_ends = torch.cumsum(lengths, 0).unsqueeze(1)
    item_of_slot = (slots.unsqueeze(0) >= block_ends).sum(dim=0)
    local = slots - (torch.cumsum(lengths, 0) - lengths)[item_of_slot]
    # Output width is the longest item, zero-padded on the right; ``frame_mask``
    # removes the padding downstream.
    width = lengths.max()
    outputs = inputs.new_zeros((batch, width, channels))
    outputs[item_of_slot, local] = flattened
    return outputs
