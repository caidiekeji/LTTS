"""Validated shared phoneme vocabulary serialization."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


class PhonemeVocabulary:
    """Bidirectional symbol/ID mapping with deterministic special-token IDs."""

    PAD = "<pad>"
    UNK = "<unk>"
    LANG_SWITCH = "<lang_switch>"
    SPACE = "<sp>"
    SPECIAL_TOKENS = (PAD, UNK, LANG_SWITCH, SPACE)

    def __init__(self, phoneme2id: Mapping[str, int]) -> None:
        mapping = dict(phoneme2id)
        if not mapping:
            raise ValueError("Phoneme vocabulary cannot be empty.")
        if any(not isinstance(symbol, str) or not symbol for symbol in mapping):
            raise ValueError("Every phoneme symbol must be a non-empty string.")
        if any(not isinstance(index, int) or isinstance(index, bool) for index in mapping.values()):
            raise ValueError("Phoneme IDs must be integers.")
        if sorted(mapping.values()) != list(range(len(mapping))):
            raise ValueError("Phoneme IDs must be unique and contiguous from zero.")
        missing = set(self.SPECIAL_TOKENS) - set(mapping)
        if missing:
            raise ValueError(f"Missing special phonemes: {sorted(missing)}")
        self._phoneme2id = MappingProxyType(mapping)
        self._id2phoneme = MappingProxyType(
            {index: symbol for symbol, index in mapping.items()}
        )

    @classmethod
    def from_symbols(cls, symbols: Iterable[str]) -> "PhonemeVocabulary":
        """Build a deterministic corpus-derived vocabulary."""

        unique = set(symbols)
        if any(not isinstance(symbol, str) or not symbol for symbol in unique):
            raise ValueError("Vocabulary symbols must be non-empty strings.")
        ordered = list(cls.SPECIAL_TOKENS)
        ordered.extend(sorted(unique - set(cls.SPECIAL_TOKENS)))
        return cls({symbol: index for index, symbol in enumerate(ordered)})

    @classmethod
    def load(cls, path: str | Path) -> "PhonemeVocabulary":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict):
            raise ValueError("phoneme2id.json must contain one JSON object.")
        return cls(raw)

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(dict(self._phoneme2id), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(output)

    def encode(self, symbols: Iterable[str], *, strict: bool = False) -> list[int]:
        unknown_id = self._phoneme2id[self.UNK]
        encoded = []
        for symbol in symbols:
            if symbol not in self._phoneme2id and strict:
                raise KeyError(f"Phoneme is absent from vocabulary: {symbol!r}")
            encoded.append(self._phoneme2id.get(symbol, unknown_id))
        return encoded

    @property
    def phoneme2id(self) -> Mapping[str, int]:
        return self._phoneme2id

    @property
    def id2phoneme(self) -> Mapping[int, str]:
        return self._id2phoneme

    def __len__(self) -> int:
        return len(self._phoneme2id)
