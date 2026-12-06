"""Train the bilingual FastSpeech2 acoustic model from prepared features."""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from my_tts.data import TTSDataset, collate_tts, read_prepared_manifest
from my_tts.frontend import PhonemeVocabulary
from my_tts.models import FastSpeech2, FastSpeech2Config
from my_tts.runtime import checkpoint_meta, vocabulary_fingerprint
from my_tts.training.losses import LossWeights
from my_tts.training.trainer import (
    FastSpeech2Trainer,
    TrainConfig,
    build_tensorboard_writer,
)
from my_tts.utils.config import load_config, load_model_sections


def _dataset_split(samples, validation_ratio: float):
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be in (0, 1).")
    total = len(samples)
    validation_count = max(1, int(round(total * validation_ratio)))
    if total - validation_count < 1:
        raise ValueError("At least one training sample is required after splitting.")
    return samples[validation_count:], samples[:validation_count]


def _verify_vocabulary_size(vocabulary: PhonemeVocabulary, vocab_size: int) -> None:
    """Fail before training if the embedding cannot represent the vocabulary."""

    largest = max(vocabulary.phoneme2id.values())
    if largest >= vocab_size:
        raise ValueError(
            f"acoustic.vocab_size={vocab_size} cannot represent vocabulary ID "
            f"{largest}; set it to at least {len(vocabulary)}."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True, help="phoneme2id.json.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override training.batch_size (lower it when the box runs out of RAM).",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--audio-config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Audio section recorded in the checkpoint meta (mel layout).",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    torch.manual_seed(args.seed)
    sections = load_model_sections(args.model_config)
    vocabulary = PhonemeVocabulary.load(args.vocab)
    _verify_vocabulary_size(vocabulary, int(sections.acoustic["vocab_size"]))
    model = FastSpeech2(FastSpeech2Config(**sections.acoustic))
    training_section = dict(sections.training)
    if args.batch_size is not None:
        training_section["batch_size"] = args.batch_size
    train_config = TrainConfig(**training_section)
    loss_weights = LossWeights(**sections.loss)
    # AdamW's betas/eps follow the FastSpeech2 reference; Noam sets the LR.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)

    samples = read_prepared_manifest(args.prepared)
    train_samples, validation_samples = _dataset_split(samples, args.validation_ratio)
    train_loader = DataLoader(
        TTSDataset(train_samples),
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=train_config.num_workers,
        collate_fn=collate_tts,
    )
    validation_loader = DataLoader(
        TTSDataset(validation_samples),
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
        collate_fn=collate_tts,
    )

    audio = load_config(args.audio_config).audio
    if audio.n_mels != model.config.n_mels:
        raise ValueError(
            f"audio.n_mels={audio.n_mels} does not match acoustic.n_mels="
            f"{model.config.n_mels}; the checkpoint would advertise a mel layout "
            f"the model does not produce."
        )
    meta = checkpoint_meta(
        sample_rate=audio.sample_rate,
        n_mels=audio.n_mels,
        hop_length=audio.hop_length,
        vocab_size=model.config.vocab_size,
        vocabulary=args.vocab,
    )
    meta["vocabulary_fingerprint"] = vocabulary_fingerprint(vocabulary)

    trainer = FastSpeech2Trainer(
        model,
        optimizer,
        train_config,
        loss_weights,
        checkpoint_root=args.checkpoint_dir,
        meta=meta,
    )
    # ``load_checkpoint`` returns the first epoch still to be run.
    start_epoch = trainer.load_checkpoint(args.resume) if args.resume else 0
    writer = build_tensorboard_writer(args.log_dir) if args.log_dir else None
    try:
        for epoch in range(start_epoch, train_config.epochs):
            metrics = trainer.train_epoch(train_loader, epoch, writer)
            logging.info("epoch=%d mean_loss=%.4f", epoch, metrics["loss"])
            if (epoch + 1) % train_config.validate_interval_epochs == 0:
                report = trainer.validate(validation_loader)
                logging.info(
                    "validation mel_l1=%.4f mel_mcd_approx_db=%.3f f0_rmse_hz=%.3f zh_mel=%.4f en_mel=%.4f",
                    report.mel_l1,
                    report.mel_mcd_approx_db,
                    report.f0_rmse_hz,
                    report.by_language_mel_l1.get("ZH", float("nan")),
                    report.by_language_mel_l1.get("EN", float("nan")),
                )
                if writer is not None:
                    writer.add_scalar("val/mel_l1", report.mel_l1, epoch)
                    writer.add_scalar(
                        "val/mel_mcd_approx_db",
                        report.mel_mcd_approx_db,
                        epoch,
                    )
                    writer.add_scalar("val/f0_rmse_hz", report.f0_rmse_hz, epoch)
                    for language, value in report.by_language_mel_l1.items():
                        writer.add_scalar(f"val/{language}_mel_l1", value, epoch)
                trainer.save_checkpoint(epoch, name=f"epoch_{epoch:04d}.pt")
            trainer.save_checkpoint(epoch)
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    main()
