"""Length regulation: exact expansion, dynamic widths, and ONNX traceability.

The bugs these tests pin down all had the same shape: a Python ``int`` derived
from a tensor shape, which the tracer freezes.  They only surfaced when the
exported graph was run at a length other than the traced one, so every test here
exports and then probes a *different* length.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from my_tts.models import FastSpeech2, FastSpeech2Config
from my_tts.models.fastspeech2 import _repeat_frames
from tests.model_fixtures import tiny_acoustic_hparams


def tiny_model() -> FastSpeech2:
    torch.manual_seed(0)
    return FastSpeech2(FastSpeech2Config(**tiny_acoustic_hparams()))


def _reference_expansion(inputs: torch.Tensor, durations: torch.Tensor) -> torch.Tensor:
    """Batch-wise expansion written with a Python loop, as ground truth."""

    width = int(durations.sum(dim=1).max())
    padded = inputs.new_zeros((inputs.shape[0], width, inputs.shape[2]))
    for item in range(inputs.shape[0]):
        cursor = 0
        for phoneme in range(durations.shape[1]):
            for _ in range(int(durations[item, phoneme])):
                padded[item, cursor] = inputs[item, phoneme]
                cursor += 1
    return padded


def test_expansion_matches_loop_reference() -> None:
    """Zero durations (padding) contribute no frame; every other frame is copied."""

    inputs = torch.arange(4 * 8).reshape(1, 4, 8).float()
    durations = torch.tensor([[2, 0, 3, 1]])
    expanded = _repeat_frames(inputs, durations)

    assert expanded.shape == (1, 6, 8)
    torch.testing.assert_close(expanded, _reference_expansion(inputs, durations))


def test_expansion_handles_multiple_batch_items() -> None:
    """Each item expands independently and shorter items are zero-padded."""

    inputs = torch.arange(2 * 4 * 3).reshape(2, 4, 3).float()
    durations = torch.tensor([[1, 1, 0, 0], [2, 2, 2, 2]])
    expanded = _repeat_frames(inputs, durations)

    assert expanded.shape == (2, 8, 3)
    torch.testing.assert_close(expanded, _reference_expansion(inputs, durations))


def test_expansion_rejects_all_zero_durations() -> None:
    with pytest.raises(ValueError, match="no frames"):
        _repeat_frames(torch.zeros(1, 3, 4), torch.zeros(1, 3, dtype=torch.long))


def test_length_regulate_pads_to_requested_width() -> None:
    """A fixed target width is honoured regardless of the real frame count."""

    inputs = torch.ones(1, 4, 2)
    durations = torch.tensor([[1, 1, 1, 1]])
    widened = FastSpeech2.length_regulate(inputs, durations, 10)

    assert widened.shape == (1, 10, 2)
    # The four real frames survive; the padding is exactly zero.
    assert torch.all(widened[:, :4] == 1)
    assert torch.all(widened[:, 4:] == 0)


def test_length_regulate_truncates_beyond_target() -> None:
    inputs = torch.arange(1 * 6 * 2).reshape(1, 6, 2).float()
    durations = torch.ones(1, 6, dtype=torch.long)
    narrowed = FastSpeech2.length_regulate(inputs, durations, 3)

    assert narrowed.shape == (1, 3, 2)
    torch.testing.assert_close(narrowed, inputs[:, :3])


def _export(model: FastSpeech2, path, *, traced_length: int, frames: int) -> None:
    from my_tts.export.onnx import AcousticExportModule

    module = AcousticExportModule(model, fixed_frames=frames).eval()
    torch.onnx.export(
        module,
        (
            torch.zeros(1, traced_length, dtype=torch.long),
            torch.zeros(1, traced_length, dtype=torch.long),
            torch.ones(1, traced_length, dtype=torch.bool),
        ),
        str(path),
        input_names=["phoneme_ids", "language_ids", "phoneme_mask"],
        output_names=["mel"],
        dynamic_axes={
            "phoneme_ids": {1: "phonemes"},
            "language_ids": {1: "phonemes"},
            "phoneme_mask": {1: "phonemes"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )


@pytest.mark.parametrize("probe_length", [1, 3, 8, 13, 21, 34])
def test_exported_acoustic_runs_at_unseen_lengths(tmp_path: Path, probe_length: int) -> None:
    """The exported graph must accept any text length, not only the traced one.

    Regression test for three separate shape freeze-ups: ``repeat_interleave``
    lowering to ``Loop``/``ConcatFromSequence``, ``SelfAttention`` reshaping with
    a Python ``time``, and the length regulator's mask width.  All three failed
    only when the probe length differed from the traced length.
    """

    onnxruntime = pytest.importorskip("onnxruntime")
    model = tiny_model().eval()
    path = tmp_path / "acoustic.onnx"
    traced_length, frames = 16, 40
    _export(model, path, traced_length=traced_length, frames=frames)

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(probe_length)
    phoneme_ids = rng.integers(0, model.config.vocab_size, size=(1, probe_length)).astype(
        np.int64
    )
    language_ids = rng.integers(0, model.config.n_languages, size=(1, probe_length)).astype(
        np.int64
    )
    mask = np.ones((1, probe_length), dtype=bool)

    with torch.inference_mode():
        reference = model(
            torch.from_numpy(phoneme_ids),
            torch.from_numpy(language_ids),
            torch.from_numpy(mask),
            durations=None,
            pitch=None,
            energy=None,
            fixed_frames=frames,
        ).mel.numpy()
    exported = session.run(
        None,
        {
            "phoneme_ids": phoneme_ids,
            "language_ids": language_ids,
            "phoneme_mask": mask,
        },
    )[0]

    assert exported.shape == reference.shape == (1, frames, model.config.n_mels)
    # Different ONNX kernels reorder float summation, so equality is not exact;
    # 1e-3 still catches a genuinely wrong graph by orders of magnitude.
    assert float(np.max(np.abs(exported - reference))) < 1e-3

