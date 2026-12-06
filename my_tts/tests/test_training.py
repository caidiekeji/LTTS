"""Training mechanics: masked loss, Noam schedule, overfit and checkpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from my_tts.interfaces import Language
from my_tts.models import FastSpeech2, FastSpeech2Config
from my_tts.training.losses import LossWeights, compute_acoustic_loss
from my_tts.training.metrics import f0_rmse, mel_mcd
from my_tts.training.scheduler import NoamLRScheduler
from my_tts.training.trainer import FastSpeech2Trainer, TrainConfig
from tests.model_fixtures import tiny_acoustic_hparams


def tiny_model() -> FastSpeech2:
    torch.manual_seed(0)
    return FastSpeech2(FastSpeech2Config(**tiny_acoustic_hparams()))


def make_batch(length: int = 4) -> dict[str, torch.Tensor]:
    phoneme_ids = torch.tensor([[1, 2, 3, 4]])
    language_ids = torch.tensor([[Language.ZH, Language.ZH, Language.EN, Language.EN]])
    mask = torch.ones(1, length, dtype=torch.bool)
    durations = torch.ones(1, length, dtype=torch.long)
    return {
        "phoneme_ids": phoneme_ids,
        "language_ids": language_ids,
        "phoneme_mask": mask,
        "duration": durations,
        "mel": torch.rand(1, length, 8),
        "mel_mask": torch.ones(1, length, dtype=torch.bool),
        "pitch": torch.rand(1, length),
        "energy": torch.rand(1, length),
        "voiced_mask": torch.ones(1, length, dtype=torch.bool),
    }


def test_masked_loss_equals_manual_computation() -> None:
    model = tiny_model()
    batch = make_batch()
    prediction = model(
        batch["phoneme_ids"],
        batch["language_ids"],
        batch["phoneme_mask"],
        durations=batch["duration"],
        pitch=batch["pitch"],
        energy=batch["energy"],
    )

    report = compute_acoustic_loss(
        prediction,
        mel_target=batch["mel"],
        mel_mask=batch["mel_mask"],
        duration_target=batch["duration"],
        duration_mask=batch["phoneme_mask"],
        pitch_target=batch["pitch"],
        pitch_prediction_mask=prediction.phoneme_mask,
        voiced_mask=batch["voiced_mask"],
        energy_target=batch["energy"],
        energy_prediction_mask=prediction.phoneme_mask,
        language_ids=batch["language_ids"],
    )

    manual_mel = (prediction.mel - batch["mel"]).abs().mean()
    assert torch.isclose(report.total.new_tensor(report.components["mel_l1"]), manual_mel)
    assert report.total.requires_grad
    assert "ZH_mel_l1" in report.by_language and "EN_mel_l1" in report.by_language


def test_unvoiced_frames_excluded_from_pitch_loss() -> None:
    model = tiny_model()
    batch = make_batch()
    batch["voiced_mask"] = torch.tensor([[True, False, False, True]])
    prediction = model(
        batch["phoneme_ids"],
        batch["language_ids"],
        batch["phoneme_mask"],
        durations=batch["duration"],
        pitch=batch["pitch"],
        energy=batch["energy"],
    )
    weights = LossWeights(mel=0.0, duration=0.0, pitch=1.0, energy=0.0)

    report = compute_acoustic_loss(
        prediction,
        mel_target=batch["mel"],
        mel_mask=batch["mel_mask"],
        duration_target=batch["duration"],
        duration_mask=batch["phoneme_mask"],
        pitch_target=batch["pitch"],
        pitch_prediction_mask=prediction.phoneme_mask,
        voiced_mask=batch["voiced_mask"],
        energy_target=batch["energy"],
        energy_prediction_mask=prediction.phoneme_mask,
        language_ids=batch["language_ids"],
        weights=weights,
    )
    expected = (
        (prediction.pitch_prediction[0, [0, 3]] - batch["pitch"][0, [0, 3]]) ** 2
    ).mean()

    assert torch.isclose(report.total, expected, atol=1e-6)


def test_noam_warmup_rises_then_decays() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.Adam([parameter], lr=1.0)
    scheduler = NoamLRScheduler(optimizer, d_model=16, warmup_steps=8)

    rates = []
    for _ in range(20):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])

    peak_index = max(range(len(rates)), key=rates.__getitem__)
    # Noam peaks at the warmup step, which equals the index after the first
    # ``warmup_steps`` scheduler updates (step numbering starts at 1).
    assert peak_index == 7
    assert rates[: peak_index + 1] == sorted(rates[: peak_index + 1])
    assert rates[peak_index + 1] < rates[peak_index]


def test_overfit_single_batch_reduces_loss_and_reloads(tmp_path: Path) -> None:
    """A tiny deterministic batch must be memorized by the full objective chain.

    The target is fixed so the comparison measures optimization progress rather
    than random-label noise.  Random padding and dropout are disabled.
    """

    torch.manual_seed(0)
    model = tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, betas=(0.9, 0.98), eps=1e-9)
    trainer = FastSpeech2Trainer(
        model,
        optimizer,
        TrainConfig(batch_size=1, epochs=1, warmup_steps=200, amp=False, num_workers=0),
        LossWeights(mel=1.0, duration=0.1, pitch=0.1, energy=0.1),
        device=torch.device("cpu"),
        checkpoint_root=tmp_path,
    )
    generator = torch.Generator().manual_seed(7)
    batch = make_batch()
    batch["mel"] = torch.rand(1, 4, 8, generator=generator) * 0.5
    batch["pitch"] = torch.rand(1, 4, generator=generator)
    batch["energy"] = torch.rand(1, 4, generator=generator)
    loader = [batch]

    first = trainer.train_epoch(loader, epoch=0)["loss"]
    losses = [trainer.train_epoch(loader, epoch=0)["loss"] for _ in range(400)]

    # Fixed-target overfitting must clearly reduce the full objective; the
    # retained first sample is a warm-initialized step that may be noisy.
    assert min(losses[:20]) < first
    assert min(losses[-50:]) < min(losses[:50])

    path = trainer.save_checkpoint(epoch=0)
    fresh = tiny_model()
    resumed = FastSpeech2Trainer(
        fresh,
        optimizer,
        TrainConfig(batch_size=1, epochs=1, warmup_steps=200, amp=False, num_workers=0),
        LossWeights(),
        device=torch.device("cpu"),
        checkpoint_root=tmp_path,
    )
    # The checkpoint stores the completed epoch; resuming yields the next one so
    # a resumed run never repeats an epoch.
    assert resumed.load_checkpoint(path) == 1
    for key, value in model.state_dict().items():
        assert torch.equal(value, fresh.state_dict()[key]), key


def test_mcd_is_zero_for_identical_and_positive_otherwise() -> None:
    mel = torch.rand(16, 8).numpy()
    assert mel_mcd(mel, mel) == pytest.approx(0.0, abs=1e-6)
    assert mel_mcd(mel, mel + 0.5) > 0.0


def test_f0_rmse_rejects_frame_mismatch() -> None:
    with pytest.raises(ValueError, match="share one shape"):
        f0_rmse(
            torch.zeros(3).numpy(),
            torch.zeros(4).numpy(),
            torch.ones(3, dtype=torch.bool).numpy(),
        )


def test_checkpoint_is_loadable_by_the_runtime(tmp_path: Path) -> None:
    """A checkpoint written by training must satisfy the deployment loader.

    Training used to write only ``{model, optimizer, ...}`` with no ``kind``, so
    ``my_tts.runtime`` rejected every freshly trained model and deployment needed
    an undocumented conversion step.  This asserts the round-trip instead.
    """

    from my_tts.runtime import load_acoustic_checkpoint

    model = tiny_model()
    trainer = FastSpeech2Trainer(
        model,
        torch.optim.AdamW(model.parameters(), lr=1e-3),
        TrainConfig(batch_size=1, epochs=1, warmup_steps=10, amp=False, num_workers=0),
        LossWeights(),
        device=torch.device("cpu"),
        checkpoint_root=tmp_path,
        meta={"sample_rate": 22050, "n_mels": 8, "hop_length": 256, "vocab_size": 16},
    )
    path = trainer.save_checkpoint(epoch=0)

    reloaded, meta = load_acoustic_checkpoint(path)
    assert reloaded.config == model.config
    assert meta["n_mels"] == 8 and meta["hop_length"] == 256
    for key, value in model.state_dict().items():
        assert torch.equal(value, reloaded.state_dict()[key]), key


def test_checkpoint_rejects_meta_config_disagreement(tmp_path: Path) -> None:
    """A mismatched meta is a start-up failure, not a silently wrong model."""

    from my_tts.runtime import CheckpointError, load_acoustic_checkpoint

    model = tiny_model()
    trainer = FastSpeech2Trainer(
        model,
        torch.optim.AdamW(model.parameters(), lr=1e-3),
        TrainConfig(batch_size=1, epochs=1, warmup_steps=10, amp=False, num_workers=0),
        LossWeights(),
        device=torch.device("cpu"),
        checkpoint_root=tmp_path,
        # vocab_size disagrees with the model's own embedding table.
        meta={"sample_rate": 22050, "n_mels": 8, "hop_length": 256, "vocab_size": 99},
    )
    path = trainer.save_checkpoint(epoch=0)

    with pytest.raises(CheckpointError, match="vocab_size"):
        load_acoustic_checkpoint(path)


def test_frame_l1_accepts_arrays_and_tensors() -> None:
    """Validation calls it with tensors for a batch and arrays per language."""

    from my_tts.training.metrics import frame_l1

    tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert frame_l1(tensor, tensor) == pytest.approx(0.0)
    assert frame_l1(tensor.numpy(), tensor.numpy()) == pytest.approx(0.0)
    assert frame_l1(tensor, tensor + 1.0) == pytest.approx(1.0)
    # Mixed inputs are the exact case that used to raise AttributeError.
    assert frame_l1(tensor.numpy(), tensor + 1.0) == pytest.approx(1.0)


def test_frame_l1_rejects_prediction_longer_than_target() -> None:
    from my_tts.training.metrics import frame_l1

    with pytest.raises(ValueError, match="must not exceed"):
        frame_l1(torch.zeros(1, 5), torch.zeros(1, 4))
