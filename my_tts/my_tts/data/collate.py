"""Padding and batching for mixed Chinese/English FastSpeech2 samples."""

from __future__ import annotations

from typing import Any

import torch


def collate_tts(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-length text and acoustic sequences into aligned tensors."""

    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    batch_size = len(batch)
    max_phonemes = max(int(item["phoneme_ids"].numel()) for item in batch)
    max_frames = max(int(item["mel"].shape[0]) for item in batch)
    n_mels = int(batch[0]["mel"].shape[1])
    if any(int(item["mel"].shape[1]) != n_mels for item in batch):
        raise ValueError("Every batch item must use the same mel dimension.")

    phoneme_ids = torch.zeros(batch_size, max_phonemes, dtype=torch.long)
    # Language padding uses ZH=0 plus a false mask; the acoustic model must
    # ignore masked positions, so no fake fourth language embedding is needed.
    language_ids = torch.zeros(batch_size, max_phonemes, dtype=torch.long)
    durations = torch.zeros(batch_size, max_phonemes, dtype=torch.long)
    phoneme_mask = torch.zeros(batch_size, max_phonemes, dtype=torch.bool)
    mel = torch.zeros(batch_size, max_frames, n_mels, dtype=torch.float32)
    pitch = torch.zeros(batch_size, max_frames, dtype=torch.float32)
    energy = torch.zeros(batch_size, max_frames, dtype=torch.float32)
    voiced_mask = torch.zeros(batch_size, max_frames, dtype=torch.bool)
    mel_mask = torch.zeros(batch_size, max_frames, dtype=torch.bool)

    phoneme_lengths = []
    mel_lengths = []
    for index, item in enumerate(batch):
        text_length = int(item["phoneme_ids"].numel())
        frame_length = int(item["mel"].shape[0])
        if int(item["language_ids"].numel()) != text_length:
            raise ValueError("Phoneme and language lengths differ in a batch item.")
        if int(item["duration"].numel()) != text_length:
            raise ValueError("Phoneme and duration lengths differ in a batch item.")
        if int(item["duration"].sum()) != frame_length:
            raise ValueError("Duration sum and mel length differ in a batch item.")

        phoneme_ids[index, :text_length] = item["phoneme_ids"]
        language_ids[index, :text_length] = item["language_ids"]
        durations[index, :text_length] = item["duration"]
        phoneme_mask[index, :text_length] = True
        mel[index, :frame_length] = item["mel"]
        pitch[index, :frame_length] = item["pitch"]
        energy[index, :frame_length] = item["energy"]
        voiced_mask[index, :frame_length] = item["voiced_mask"]
        mel_mask[index, :frame_length] = True
        phoneme_lengths.append(text_length)
        mel_lengths.append(frame_length)

    return {
        "utterance_id": [item["utterance_id"] for item in batch],
        "speaker": [item["speaker"] for item in batch],
        "phoneme_ids": phoneme_ids,
        "language_ids": language_ids,
        "duration": durations,
        "phoneme_mask": phoneme_mask,
        "mel": mel,
        "pitch": pitch,
        "energy": energy,
        "voiced_mask": voiced_mask,
        "mel_mask": mel_mask,
        "phoneme_lengths": torch.tensor(phoneme_lengths, dtype=torch.long),
        "mel_lengths": torch.tensor(mel_lengths, dtype=torch.long),
    }
