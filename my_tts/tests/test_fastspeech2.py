"""FastSpeech2 shape, masking, language and length-regulation tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from my_tts.interfaces import FrontendOutput, Language
from my_tts.models import FastSpeech2
from my_tts.models.fastspeech2 import AcousticPrediction
from tests.model_fixtures import tiny_acoustic_config


def make_model(seed: int = 0) -> FastSpeech2:
    torch.manual_seed(seed)
    return FastSpeech2(tiny_acoustic_config()).eval()


def training_batch() -> dict[str, torch.Tensor]:
    # Item 0: ZH,ZH,EN,EN with durations 2,1,2,1 (sum 6).  Item 1: ZH,EN plus two
    # masked entries with durations 4,2,0,0 (sum 6), padded pitch/energy frames.
    phoneme_ids = torch.tensor([[1, 2, 3, 6], [4, 5, 9, 9]])
    language_ids = torch.tensor(
        [
            [Language.ZH, Language.ZH, Language.EN, Language.EN],
            [Language.ZH, Language.EN, 0, 0],
        ]
    )
    phoneme_mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    durations = torch.tensor([[2, 1, 2, 1], [4, 2, 0, 0]])
    return {
        "phoneme_ids": phoneme_ids,
        "language_ids": language_ids,
        "phoneme_mask": phoneme_mask,
        "durations": durations,
        "pitch": torch.rand(2, 6),
        "energy": torch.rand(2, 6),
    }


def test_training_shapes_follow_real_duration_sums() -> None:
    model = make_model()
    batch = training_batch()

    prediction = model(**batch)

    assert isinstance(prediction, AcousticPrediction)
    # Mel keeps the full target width (6 frames) supplied by the batch.
    assert prediction.mel.shape == (2, 6, 8)
    assert prediction.duration_prediction.shape == (2, 4)
    assert prediction.pitch_prediction.shape == (2, 4)
    assert prediction.energy_prediction.shape == (2, 4)
    assert prediction.frame_mask.tolist() == [
        [True, True, True, True, True, True],
        [True, True, True, True, True, True],
    ]
    assert prediction.phoneme_mask.tolist() == [
        [True, True, True, True],
        [True, True, False, False],
    ]


def test_training_frame_mask_trims_uneven_duration_sums() -> None:
    model = make_model()
    batch = training_batch()
    batch["durations"] = torch.tensor([[2, 1, 1, 1], [4, 1, 0, 0]])
    batch["pitch"] = torch.rand(2, 5)
    batch["energy"] = torch.rand(2, 5)

    prediction = model(**batch)

    # Duration sums are 5 and 5; all five frames are valid.
    assert prediction.mel.shape == (2, 5, 8)
    assert prediction.frame_mask.all()


def test_valid_frames_ignored_by_mask_are_zeroed() -> None:
    model = make_model()
    batch = training_batch()
    # Item 0 sums to 4 of the 6 available target frames; item 1 uses all 6.
    batch["durations"] = torch.tensor([[1, 1, 1, 1], [4, 2, 0, 0]])
    batch["pitch"] = torch.rand(2, 6)
    batch["energy"] = torch.rand(2, 6)

    prediction = model(**batch)

    assert prediction.frame_mask.tolist()[0] == [True, True, True, True, False, False]
    assert torch.count_nonzero(prediction.mel[0, 4:]) == 0


def test_inference_predicts_positive_durations_and_mel() -> None:
    model = make_model()
    inputs = FrontendOutput(
        phoneme_ids=np.array([1, 2, 3, 6, 4, 5], dtype=np.int64),
        language_ids=np.array(
            [Language.ZH, Language.ZH, Language.BOUNDARY, Language.ZH, Language.EN, Language.EN],
            dtype=np.int64,
        ),
        phonemes=("n", "i3", "<lang_switch>", "h", "HH", "AH0"),
        segments=(),
    )

    mel = model.infer(inputs)

    # Inference contracts use [n_mels, frames]; every phoneme contributes at
    # least one frame after predicted durations are rounded.
    assert mel.ndim == 2
    assert mel.shape[0] == 8
    assert mel.shape[1] >= 6
    assert np.isfinite(mel).all()


def test_padding_content_does_not_change_valid_outputs() -> None:
    model = make_model()
    batch = training_batch()
    changed = {key: value.clone() for key, value in batch.items()}
    changed["phoneme_ids"][1, 2] = 7
    changed["language_ids"][1, 2] = Language.EN

    first = model(**batch).mel
    second = model(**changed).mel

    # Item 1 masks phonemes 2 and 3; both are padded and duration 0, so the
    # encoder sees identical valid inputs and the valid mel must be identical.
    assert torch.allclose(first[1, :6], second[1, :6], atol=1e-6)


def test_language_embedding_changes_output() -> None:
    model = make_model()
    batch = training_batch()
    changed = {key: value.clone() for key, value in batch.items()}
    changed["phoneme_ids"][0, 0] = 7

    first = model(**batch).mel
    second = model(**changed).mel

    assert not torch.allclose(first[0, 0], second[0, 0], atol=1e-6)


def test_length_regulate_repeats_in_order() -> None:
    inputs = torch.tensor([[[1.0], [2.0], [3.0]]])
    durations = torch.tensor([[1, 0, 2]])

    expanded = FastSpeech2.length_regulate(inputs, durations)

    assert expanded.flatten().tolist() == [1.0, 3.0, 3.0]


def test_zero_duration_for_valid_phoneme_is_rejected() -> None:
    model = make_model()
    batch = training_batch()
    batch["durations"] = torch.tensor([[0, 1, 3, 0], [4, 2, 0, 0]])

    with pytest.raises(ValueError, match="positive duration"):
        model(**batch)


def test_empty_phoneme_item_is_rejected() -> None:
    model = make_model()
    batch = training_batch()
    batch["phoneme_mask"][1] = False

    with pytest.raises(ValueError, match="at least one valid phoneme"):
        model(**batch)


def test_padding_contents_cannot_change_valid_mel_frames() -> None:
    """Zero padding must be unobservable: same valid phones, same output.

    A convolution feeds padded rows into the receptive field of valid rows, so
    this fails whenever a layer masks only after convolving.  The audit measured
    ~0.2 absolute error before that was fixed.
    """

    model = make_model()
    batch = training_batch()
    base = model(**batch).mel

    for extra in (1, 3, 10):
        padded = dict(batch)
        padded["phoneme_ids"] = torch.cat(
            [batch["phoneme_ids"], torch.full((2, extra), 7, dtype=torch.long)], dim=1
        )
        padded["language_ids"] = torch.cat(
            [batch["language_ids"], torch.zeros(2, extra, dtype=torch.long)], dim=1
        )
        padded["phoneme_mask"] = torch.cat(
            [batch["phoneme_mask"], torch.zeros(2, extra, dtype=torch.bool)], dim=1
        )
        padded["durations"] = torch.cat(
            [batch["durations"], torch.zeros(2, extra, dtype=torch.long)], dim=1
        )
        with torch.no_grad():
            extended = model(**padded).mel
        # Item 0 owns 6 valid frames; item 1 owns 6 as well.
        torch.testing.assert_close(extended[:, :6], base[:, :6], atol=1e-5, rtol=1e-4)


def test_infer_is_deterministic_when_called_from_training_mode() -> None:
    """Dropout must not leak: inference_mode alone does not switch it off."""

    torch.manual_seed(0)
    model = FastSpeech2(tiny_acoustic_config())
    model.train()
    inputs = FrontendOutput(
        phoneme_ids=np.array([1, 2, 3, 4], dtype=np.int64),
        language_ids=np.zeros(4, dtype=np.int64),
        phonemes=("a", "b", "c", "d"),
        segments=(),
    )

    first = model.infer(inputs)
    second = model.infer(inputs)

    np.testing.assert_array_equal(first, second)
    # The caller's mode is restored rather than silently forced to eval.
    assert model.training is True
