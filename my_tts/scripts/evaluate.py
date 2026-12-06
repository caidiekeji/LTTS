"""Evaluate a trained acoustic checkpoint on prepared validation features."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from my_tts.data import TTSDataset, collate_tts, read_prepared_manifest
from my_tts.models import FastSpeech2, FastSpeech2Config
from my_tts.training.trainer import FastSpeech2Trainer, TrainConfig
from my_tts.training.losses import LossWeights
from my_tts.utils.config import load_model_sections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    sections = load_model_sections(args.model_config)
    model = FastSpeech2(FastSpeech2Config(**sections.acoustic))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    trainer = FastSpeech2Trainer(
        model,
        optimizer,
        TrainConfig(batch_size=args.batch_size, epochs=1, num_workers=0),
        LossWeights(),
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    epoch = trainer.load_checkpoint(args.checkpoint)
    loader = DataLoader(
        TTSDataset(read_prepared_manifest(args.prepared)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_tts,
    )
    report = trainer.validate(loader)
    payload = {
        **asdict(report),
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": epoch,
        "metric_note": (
            "mel_mcd_approx_db is computed from log-Mel DCT, not MFCC, and is "
            "only comparable with identically computed scores."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
