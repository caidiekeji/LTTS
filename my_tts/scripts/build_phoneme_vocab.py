"""Build phoneme2id.json from actual G2P output for a UTF-8 text corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

from my_tts.frontend.g2p import BilingualG2P
from my_tts.frontend.language import BilingualLanguageDetector
from my_tts.frontend.normalizer import TextNormalizer
from my_tts.frontend.vocabulary import PhonemeVocabulary


def build_vocabulary(corpus_path: Path) -> tuple[PhonemeVocabulary, int]:
    normalizer = TextNormalizer()
    detector = BilingualLanguageDetector()
    g2p = BilingualG2P()
    symbols: set[str] = set()
    line_count = 0

    with corpus_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            normalized = normalizer.normalize(text)
            segments = detector.detect_segments(normalized)
            if not segments:
                raise ValueError(f"No speakable text on corpus line {line_number}.")
            for segment in segments:
                symbols.update(g2p.convert(segment).phonemes)
            line_count += 1

    if line_count == 0:
        raise ValueError("The corpus contains no non-empty lines.")
    return PhonemeVocabulary.from_symbols(symbols), line_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="One utterance per line.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path.")
    args = parser.parse_args()

    vocabulary, line_count = build_vocabulary(args.input)
    vocabulary.save(args.output)
    print(
        f"Built {len(vocabulary)} phonemes from {line_count} utterances: "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()
