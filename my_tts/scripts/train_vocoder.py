"""Train the HiFi-GAN vocoder on cached log-mel / waveform pairs."""

from __future__ import annotations

import argparse
import logging
import sys
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from my_tts.data import (
    TTSDataset,
    read_prepared_manifest,
)
from my_tts.models import CombinedDiscriminator, HiFiGANConfig, HiFiGANGenerator
from my_tts.runtime import checkpoint_meta, save_checkpoint, typed_vocoder_config
from my_tts.training.trainer import build_tensorboard_writer
from my_tts.training.vocoder import (
    MelSpectrogramSpec,
    VocoderTrainConfig,
    VocoderTrainer,
)
from my_tts.utils.config import load_config, load_model_sections


def collate_vocoder(
    batch: list[dict],
    *,
    hop_length: int,
) -> dict[str, torch.Tensor]:
    """Trim every item to the shortest waveform in the batch.

    HiFi-GAN trains on fixed-length segments.  Zero-padding instead would teach
    the generator that the end of every utterance is silent; trimming to the
    common length is the same information loss without the bias.

    ``hop_length`` is passed in from the audio configuration.  Deriving it from
    a tensor shape is not safe: ``mel_linear`` is ``[n_mels, frames]`` and
    ``mel`` is ``[frames, n_mels]``, so either axis is the wrong number in one of
    the two tensors.
    """

    if hop_length <= 0:
        raise ValueError("hop_length must be positive.")
    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    shortest = min(int(item["waveform"].numel()) for item in batch)
    shortest -= shortest % hop_length
    if shortest <= 0:
        raise ValueError("Every batch item needs at least one full mel frame.")
    mel_frames = shortest // hop_length
    clipped = []
    for item in batch:
        if int(item["mel"].shape[0]) < mel_frames:
            raise ValueError(
                "A cached mel is shorter than the trimmed waveform; the cache is "
                "inconsistent with the audio it was built from."
            )
        # The generator consumes [batch, n_mels, frames]; the dataset stores
        # frames-major.  Transposing here keeps the model's contract unchanged.
        clipped.append(item["mel"][:mel_frames].transpose(0, 1))
    return {
        "waveform": torch.stack([item["waveform"][:shortest] for item in batch]),
        "mel": torch.stack(clipped),
    }


def _split(samples, validation_ratio: float):
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be in (0, 1).")
    count = max(1, int(round(len(samples) * validation_ratio)))
    if len(samples) - count < 1:
        raise ValueError("At least one training sample is required after splitting.")
    return samples[count:], samples[:count]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="default.yaml.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--epochs", type=int, default=None, help="Override the config.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override the config.")
    parser.add_argument(
        "--no-ema",
        action="store_true",
        help="Disable the exponential moving average (debugging only).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    torch.manual_seed(args.seed)
    app_config = load_config(args.config)
    sections = load_model_sections(args.model_config)
    # One shared YAML-to-dataclass normalisation: this script used to redo the
    # tuple restoration by hand and silently dropped ``discriminator_periods``
    # (and the default dilations), so a config that loaded elsewhere failed here.
    raw_vocoder = typed_vocoder_config(sections.vocoder)
    if raw_vocoder.get("n_mels") != app_config.audio.n_mels:
        logging.error(
            "vocoder.n_mels=%s does not match audio.n_mels=%s.",
            raw_vocoder.get("n_mels"),
            app_config.audio.n_mels,
        )
        return 2
    if HiFiGANConfig(**raw_vocoder).hop_length != app_config.audio.hop_length:
        logging.error(
            "The vocoder's upsampling product must equal audio.hop_length=%s.",
            app_config.audio.hop_length,
        )
        return 2
    vocoder_config = HiFiGANConfig(**raw_vocoder)

    train_config = VocoderTrainConfig(**sections.vocoder_training)
    overrides = {}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if overrides:
        from dataclasses import replace

        train_config = replace(train_config, **overrides)

    mel_spec = MelSpectrogramSpec(
        sample_rate=app_config.audio.sample_rate,
        n_fft=app_config.audio.n_fft,
        hop_length=app_config.audio.hop_length,
        win_length=app_config.audio.win_length,
        n_mels=app_config.audio.n_mels,
        fmin=app_config.audio.fmin,
        fmax=app_config.audio.fmax,
        log_floor=app_config.audio.log_floor,
    )

    samples = read_prepared_manifest(args.prepared)
    train_samples, validation_samples = _split(samples, args.validation_ratio)
    train_loader = DataLoader(
        TTSDataset(train_samples, with_vocoder=True),
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=train_config.num_workers,
        collate_fn=partial(collate_vocoder, hop_length=app_config.audio.hop_length),
    )
    validation_loader = DataLoader(
        TTSDataset(validation_samples, with_vocoder=True),
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
        collate_fn=partial(collate_vocoder, hop_length=app_config.audio.hop_length),
    )

    generator = HiFiGANGenerator(vocoder_config)
    discriminator = CombinedDiscriminator(vocoder_config.discriminator_periods)
    trainer = VocoderTrainer(
        generator,
        discriminator,
        train_config,
        mel_spec,
        checkpoint_root=args.checkpoint_dir,
    )
    if args.no_ema:
        # Keep vanilla weights for reproducibility experiments; serving quality
        # normally comes from the moving average, so this is opt-in only.
        # ``ema_decay=1`` makes every update a no-op, so the EMA copy stays equal
        # to the initial weights and the trainer keeps its normal code path.
        from dataclasses import replace as _replace

        trainer.config = _replace(train_config, ema_decay=1.0)
        trainer.copy_generator_to_ema()
        logging.warning(
            "EMA disabled: the servable checkpoint mirrors the current generator "
            "weights instead of a moving average."
        )

    start_epoch = trainer.load_checkpoint(args.resume) if args.resume else 0
    writer = build_tensorboard_writer(args.log_dir) if args.log_dir else None
    meta = checkpoint_meta(
        sample_rate=app_config.audio.sample_rate,
        n_mels=app_config.audio.n_mels,
        hop_length=vocoder_config.hop_length,
        vocab_size=int(sections.acoustic["vocab_size"]),
    )
    try:
        for epoch in range(start_epoch, train_config.epochs):
            metrics = trainer.train_epoch(train_loader, epoch, writer)
            logging.info(
                "epoch=%d generator=%.4f discriminator=%.4f mel=%.4f",
                epoch,
                metrics.get("generator_loss", float("nan")),
                metrics.get("discriminator_loss", float("nan")),
                metrics.get("mel_l1", float("nan")),
            )
            if (epoch + 1) % train_config.validate_interval_epochs == 0:
                summary = _validate(trainer, validation_loader)
                logging.info(
                    "validation mel_l1=%.4f generator=%.4f",
                    summary["mel_l1"],
                    summary["generator_loss"],
                )
                if writer is not None:
                    for name, value in summary.items():
                        writer.add_scalar(f"val/{name}", value, epoch)
                trainer.save_checkpoint(epoch, name=f"epoch_{epoch:04d}.pt")
                _export_servable(trainer, meta, args.checkpoint_dir, f"vocoder_epoch_{epoch:04d}.pt")
            trainer.save_checkpoint(epoch)
            _export_servable(trainer, meta, args.checkpoint_dir, "vocoder.pt")
    finally:
        if writer is not None:
            writer.close()
    return 0


@torch.inference_mode()
def _validate(trainer: VocoderTrainer, loader) -> dict[str, float]:
    trainer.generator.eval()
    totals = {"mel_l1": 0.0, "generator_loss": 0.0}
    steps = 0
    for batch in loader:
        mel = batch["mel"].to(trainer.device)
        waveform = batch["waveform"].to(trainer.device)
        generated = trainer.generator(mel)
        totals["mel_l1"] += float(trainer.mel_loss(generated, mel))
        steps += 1
    if steps == 0:
        raise RuntimeError("Validation loader produced no batches.")
    trainer.generator.train()
    return {name: value / steps for name, value in totals.items()}


def _export_servable(
    trainer: VocoderTrainer,
    meta: dict,
    checkpoint_dir: Path,
    name: str,
) -> Path:
    """Write a ``kind="vocoder"`` checkpoint the runtime can load directly."""

    import copy as _copy

    if trainer.config.ema_decay >= 1.0:
        serving = _copy.deepcopy(trainer.generator)
    else:
        serving = _copy.deepcopy(trainer.ema)
    return save_checkpoint(
        Path(checkpoint_dir) / name,
        kind="vocoder",
        model=serving,
        config=trainer.generator.config,
        meta={**meta, "source": "ema", "epoch": trainer.last_completed_epoch},
    )


if __name__ == "__main__":
    sys.exit(main())
