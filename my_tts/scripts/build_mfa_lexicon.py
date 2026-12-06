# -*- coding: utf-8 -*-
"""
用项目自身的 G2P 生成 MFA 词典
================================================
为什么要这样做：
MFA 默认使用 CMUdict，而本项目前端用的是自己的 G2P 规则。两者对同一个词
的发音标注存在差异（如 night 的结尾 T、water 的元音、the 的第二处弱读），
直接对齐会导致 MFA 输出的音素序列与前端序列不匹配，无法生成训练用的
duration 标注。

解法：把项目 G2P 对每个词的输出作为 MFA 的发音词典输入。这样 MFA 只负责
"在声学上找出这些音素各自的边界"，而音素符号本身与训练时完全一致。

输出格式（MFA 词典，UTF-8 制表符分隔）：
    WORD\tPH1 PH2 PH3
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def is_english_segment(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    ascii_letters = [c for c in letters if c.isascii()]
    return len(ascii_letters) / len(letters) > 0.8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", type=Path, required=True, help="train.list")
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("."))
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(args.root))
    from my_tts.frontend import BilingualTextFrontend, PhonemeVocabulary
    from my_tts.frontend.g2p import CmudictEnglishG2P
    from my_tts.frontend.normalizer import TextNormalizer
    from my_tts.frontend.language import BilingualLanguageDetector

    normalizer = TextNormalizer()
    detector = BilingualLanguageDetector()
    english_g2p = CmudictEnglishG2P()

    lexicon: dict[str, str] = {}
    conflicts: list[str] = []

    lines = [l for l in args.list.read_text(encoding="utf-8").split("\n") if l.strip()]
    for line in lines:
        _p, _v, _lang, text = line.split("|", 3)
        normalized = normalizer.normalize(text)
        for segment in detector.detect_segments(normalized):
            seg_text = getattr(segment, "text", None) or str(segment)
            if not is_english_segment(seg_text):
                continue
            words = re.findall(r"[A-Za-z']+", seg_text)
            for word in words:
                key = word.lower()
                phonemes = [p for p in english_g2p(word)
                            if p not in ("<sp>", "<lang_switch>")]
                if not phonemes:
                    continue
                pron = " ".join(phonemes)
                if key in lexicon and lexicon[key] != pron:
                    conflicts.append(f"{key}: {lexicon[key]} | {pron}")
                lexicon[key] = pron

    with args.output.open("w", encoding="utf-8", newline="\n") as fh:
        for word in sorted(lexicon):
            fh.write(f"{word}\t{lexicon[word]}\n")

    print(f"词典条目: {len(lexicon)} -> {args.output}")
    if conflicts:
        print(f"冲突（同一词多种发音）: {len(conflicts)}")
        for c in conflicts[:5]:
            print("  ", c)


if __name__ == "__main__":
    main()
