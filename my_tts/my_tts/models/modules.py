"""Shared neural building blocks for FastSpeech2 and HiFi-GAN."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class SinusoidalPositionEncoding(nn.Module):
    """Fixed sinusoidal positions; shape ``[1, T, d_model]``."""

    def __init__(self, d_model: int, max_length: int = 8192) -> None:
        super().__init__()
        if d_model <= 0 or max_length <= 0:
            raise ValueError("Position encoding dimensions must be positive.")
        positions = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(max_length, d_model, dtype=torch.float32)
        encoding[:, 0::2] = torch.sin(positions * div_term)
        encoding[:, 1::2] = torch.cos(positions * div_term[: encoding[:, 1::2].shape[1]])
        # Persistent buffers follow the module device and are excluded from
        # optimizer parameters and state_dict compatibility checks.
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, length: int | torch.SymInt, device: torch.device) -> Tensor:
        """Return positions for ``length`` steps.

        ``length`` may be a Python int (eager training) or the traced value of
        ``hidden.shape[1]`` (export).  The cap check only runs for a concrete
        integer: a symbolic length has no value to compare, and the slice below
        clamps itself to the buffer anyway, so an over-long request yields the
        full table instead of an out-of-range read.
        """

        capacity = self.encoding.shape[1]
        if isinstance(length, int):
            if length > capacity:
                raise ValueError(
                    f"Sequence length {length} exceeds position encoding capacity "
                    f"{capacity}."
                )
            return self.encoding[:, :length].to(device=device)
        # Symbolic length: keep only ``length`` rows while letting the exporter
        # trace the bound as a graph value rather than a constant.
        return self.encoding[:, :length].to(device=device)



class SelfAttention(nn.Module):
    """Multi-head self-attention written from primitives.

    ``nn.MultiheadAttention`` is not used: with PyTorch 2.15 its traced graph
    hardcodes the sequence length it was exported with ("Reshape to [traced T,
    heads, head_dim]"), so an exported model silently only works for that exact
    length.  The formulation here reshapes with ``T`` read from the input tensor
    at run time, which exports correctly and is numerically identical: same
    projections, same scaled dot-product, same masking semantics.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: Tensor, mask: Tensor) -> Tensor:
        """``mask`` is True for valid positions; padded keys never contribute."""

        if inputs.ndim != 3:
            raise ValueError("Attention expects [batch, time, channels].")
        batch, time, channels = inputs.shape
        # ``-1`` for the time axis, not ``time``: the tracer records a Python
        # integer as a constant, so a graph exported at one sequence length
        # would reject every other length at the first ``Reshape``.  Reading the
        # extent back from the tensor keeps the projection head split dynamic.
        # ``.contiguous()`` is unnecessary: ``reshape`` materialises a copy when
        # the permutation is not view-compatible.
        def split_heads(projection: nn.Linear) -> Tensor:
            return (
                projection(inputs)
                .reshape(batch, -1, self.n_heads, self.head_dim)
                .permute(0, 2, 1, 3)
            )

        query = split_heads(self.query)
        key = split_heads(self.key)
        value = split_heads(self.value)

        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        # A large negative finite bias, not -inf: an all-masked row would produce
        # NaN gradients with -inf, and a query is masked only if every key is.
        bias = mask.to(dtype=scores.dtype).unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(bias == 0, torch.finfo(scores.dtype).min)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        attended = torch.matmul(weights, value)
        attended = (
            attended.permute(0, 2, 1, 3)
            .reshape(batch, -1, channels)
        )
        return self.output(attended)


class PreLNTransformerLayer(nn.Module):
    """Pre-LayerNorm Transformer block with convolution feed-forward network."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        if kernel_size % 2 == 0:
            raise ValueError("Convolutional feed-forward kernel must be odd.")
        self.attention_norm = nn.LayerNorm(d_model)
        # Local attention block instead of nn.MultiheadAttention; see SelfAttention
        # for why the built-in module cannot be exported with a dynamic length.
        self.attention = SelfAttention(d_model, n_heads, dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn_projection = nn.Conv1d(d_model, d_ff, kernel_size, padding=kernel_size // 2)
        self.ffn_activation = nn.GELU()
        self.ffn_dropout = nn.Dropout(dropout)
        self.ffn_output = nn.Conv1d(d_ff, d_model, kernel_size, padding=kernel_size // 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: Tensor, mask: Tensor) -> Tensor:
        """``mask`` is True for valid positions and attends only within a sample."""

        # Right padding must stay zero before and after every residual/convolution
        # block.  Otherwise positional encodings or residuals at padded rows leak
        # back into valid rows through the convolution receptive field.
        inputs = inputs * mask.unsqueeze(-1).to(inputs.dtype)
        normalized = self.attention_norm(inputs)
        attended = self.attention(normalized, mask)
        outputs = inputs + self.dropout(attended)
        # Mask BEFORE the convolutional FFN, not only after it: a padded row is
        # inside the kernel's receptive field of a valid row, so zeroing after
        # the convolution would still let padding contents shift valid outputs.
        ffn_inputs = self.ffn_norm(outputs) * mask.unsqueeze(-1).to(outputs.dtype)
        hidden = self.ffn_activation(
            self.ffn_projection(ffn_inputs.transpose(1, 2))
        )
        # The hidden projection made padded rows non-zero again; re-mask before
        # the output projection so padding can never reach a valid row.
        hidden = hidden * mask.unsqueeze(1).to(hidden.dtype)
        ffn_outputs = self.dropout(self.ffn_output(hidden)).transpose(1, 2)
        outputs = outputs + ffn_outputs
        return outputs * mask.unsqueeze(-1).to(outputs.dtype)


class ConvNormStack(nn.Module):
    """Stacked conv-norm layers used by the variance adaptors."""

    def __init__(
        self,
        d_model: int,
        kernel_size: int,
        n_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("Variance adaptor kernel must be odd.")
        layers: list[nn.Module] = []
        for _ in range(n_layers):
            layers.append(
                nn.Sequential(
                    nn.Conv1d(
                        d_model,
                        d_model,
                        kernel_size,
                        padding=kernel_size // 2,
                    ),
                    nn.ReLU(),
                    # Normalize the channel axis while tensors are still [B,C,T];
                    # LayerNorm afterwards would normalize across time instead.
                    _LayerNormFirst(nn.LayerNorm(d_model)),
                    nn.Dropout(dropout),
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(self, inputs: Tensor, mask: Tensor) -> Tensor:
        outputs = inputs
        for layer in self.layers:
            outputs = layer(outputs.transpose(1, 2)).transpose(1, 2)
            # Conv padding can leak into masked positions of the residual path;
            # masking after every layer keeps padded activations deterministic.
            outputs = outputs * mask.unsqueeze(-1)
        return outputs


class _LayerNormFirst(nn.Module):
    """Apply ``LayerNorm`` on the channel-first convolution output ``[B,C,T]``."""

    def __init__(self, layer_norm: nn.LayerNorm) -> None:
        super().__init__()
        self.layer_norm = layer_norm

    def forward(self, inputs: Tensor) -> Tensor:
        return self.layer_norm(inputs.transpose(1, 2)).transpose(1, 2)


class ResidualBlock(nn.Module):
    """HiFi-GAN MRF block: stacked dilated convolutions with residual sum."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilations: tuple[int, ...],
    ) -> None:
        super().__init__()
        if not dilations or any(dilation <= 0 for dilation in dilations):
            raise ValueError("Residual block requires positive dilations.")
        self.convolutions = nn.ModuleList(
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                dilation=dilation,
                padding=(kernel_size * dilation - dilation) // 2,
            )
            for dilation in dilations
        )

    def forward(self, inputs: Tensor) -> Tensor:
        outputs = inputs
        for convolution in self.convolutions:
            residual = convolution(torch.nn.functional.leaky_relu(outputs, 0.1))
            outputs = outputs + residual
        return outputs


class MultiReceptiveFieldFusion(nn.Module):
    """Fuse parallel residual blocks with distinct kernel sizes.

    ``dilations`` is one tuple per branch, so ``len(dilations)`` must equal
    ``len(kernel_sizes)``.  A single tuple is also accepted and shared by every
    branch, which is what HiFi-GAN V1 uses: its three kernels all run the
    ``(1, 3, 5)`` dilation pattern.  Distinguishing the two cases matters because
    ``(1, 3, 5)`` and ``((1, 3, 5),)`` describe one and three branches
    respectively, and silently accepting either for a multi-kernel bank would
    either repeat a block or drop branches.
    """

    def __init__(
        self,
        channels: int,
        kernel_sizes: tuple[int, ...],
        dilations: tuple[int, ...] | tuple[tuple[int, ...], ...],
    ) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("MRF requires a positive channel count.")
        if not kernel_sizes:
            raise ValueError("MRF requires at least one kernel size.")
        if any(kernel <= 0 or kernel % 2 == 0 for kernel in kernel_sizes):
            # The residual convs use "same"-style padding derived from an odd
            # kernel; an even kernel would shift the output by half a sample.
            raise ValueError("MRF kernel sizes must be positive and odd.")
        normalized = self._normalise_dilations(kernel_sizes, dilations)
        self.blocks = nn.ModuleList(
            ResidualBlock(channels, kernel_size, branch_dilations)
            for kernel_size, branch_dilations in zip(kernel_sizes, normalized, strict=True)
        )

    @staticmethod
    def _normalise_dilations(
        kernel_sizes: tuple[int, ...],
        dilations: tuple[int, ...] | tuple[tuple[int, ...], ...],
    ) -> tuple[tuple[int, ...], ...]:
        if not dilations:
            raise ValueError("MRF requires dilations.")
        if all(isinstance(item, int) for item in dilations):
            shared = tuple(int(item) for item in dilations)
            return (shared,) * len(kernel_sizes)
        per_branch = tuple(tuple(int(v) for v in item) for item in dilations)
        if len(per_branch) != len(kernel_sizes):
            raise ValueError(
                f"MRF received {len(kernel_sizes)} kernel sizes but "
                f"{len(per_branch)} dilation tuples; they must correspond one to one."
            )
        return per_branch

    def forward(self, inputs: Tensor) -> Tensor:
        # Parallel branches are summed, as in the published HiFi-GAN MRF design;
        # averaging would attenuate the shared residual contribution per branch.
        return torch.stack([block(inputs) for block in self.blocks], dim=0).sum(dim=0)
