# -*- coding: utf-8 -*-
"""为 MFA 中文词典补齐缺失词条。

为什么需要
----------
MFA 对词典里没有的词输出 spn（OOV 占位符），整个词只有一个音段，
没有任何音素级时长信息。这样的词无法参与真实对齐。

做法
----
用 pypinyin 取每个字的拼音（声母 + 带调韵母），再用「拼音 -> MFA 音段」
规则拼出音段序列。规则来自对词典 7.5 万条目的统计，是数据驱动的，
不是凭记忆手写。

用法：
  python build_zh_lexicon.py --dict <原词典> --extra-text <补充语料txt> \
      --output <新词典>
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from pypinyin import Style, pinyin

HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

# 拼音声母 -> MFA 声母音段
INITIAL_2_MFA = {
    "b": "p", "p": "pʰ", "m": "m", "f": "f",
    "d": "t", "t": "tʰ", "n": "n", "l": "l",
    "g": "k", "k": "kʰ", "h": "x",
    "j": "tɕ", "q": "tɕʰ", "x": "ɕ",
    "zh": "ʈʂ", "ch": "ʈʂʰ", "sh": "ʂ", "r": "ʐ",
    "z": "ts", "c": "tsʰ", "s": "s",
}

# 带调韵母 -> MFA 音段（含声调符号，挂在韵腹上）
# 写法：项目/pypinyin 的 FINALS_TONE3 形式，如 an1 / uan3 / iang4
TONE_MARK = {"1": "˥", "2": "˧˥", "3": "˨˩˦", "4": "˥˩", "5": ""}

# 韵母基 -> (介音, 韵腹, 韵尾)
FINAL_2_MFA = {
    "a": ("", "a", ""),
    "o": ("", "o", ""),
    "e": ("", "o", ""),
    "i": ("", "i", ""),
    "u": ("", "u", ""),
    "v": ("", "y", ""),
    "er": ("", "o", "ɻ"),
    "ai": ("", "aj", ""),
    "ei": ("", "ej", ""),
    "ao": ("", "aw", ""),
    "ou": ("", "ow", ""),
    "an": ("", "a", "n"),
    "en": ("", "ə", "n"),
    "ang": ("", "a", "ŋ"),
    "eng": ("", "o", "ŋ"),
    "ong": ("", "u", "ŋ"),
    "in": ("", "i", "n"),
    "ing": ("", "i", "ŋ"),
    "vn": ("", "y", "n"),
    "ia": ("j", "a", ""),
    "ie": ("j", "e", ""),
    "iao": ("j", "aw", ""),
    "iou": ("j", "ow", ""),
    "ian": ("j", "e", "n"),
    "iang": ("j", "a", "ŋ"),
    "iong": ("j", "u", "ŋ"),
    "ua": ("w", "a", ""),
    "uo": ("w", "o", ""),
    "uai": ("w", "aj", ""),
    "uei": ("w", "ej", ""),
    "uan": ("w", "a", "n"),
    "uen": ("w", "ə", "n"),
    "uang": ("w", "a", "ŋ"),
    "ueng": ("w", "ə", "ŋ"),
    "ve": ("ɥ", "e", ""),
    "van": ("ɥ", "e", "n"),
}

# 零声母音节的韵母写法（pypinyin 的 FINALS_TONE3 结果）
ZERO_FINAL = {
    "i": "i", "ia": "ia", "ie": "ie", "iao": "iao", "iou": "iou",
    "ian": "ian", "iang": "iang", "iong": "iong", "in": "in", "ing": "ing",
    "u": "u", "ua": "ua", "uo": "uo", "uai": "uai", "uei": "uei",
    "uan": "uan", "uen": "uen", "uang": "uang", "ueng": "ueng",
    "v": "v", "ve": "ve", "van": "van", "vn": "vn",
}


def char_to_segments(ch: str) -> list[str] | None:
    """单个汉字 -> MFA 音段序列（含声调）"""
    ini = pinyin(ch, style=Style.INITIALS, neutral_tone_with_five=True, errors=list)[0][0]
    fin = pinyin(ch, style=Style.FINALS_TONE3, neutral_tone_with_five=True, errors=list)[0][0]
    if not fin:
        return None

    tone = fin[-1] if fin[-1] in "12345" else "5"
    base = fin[:-1] if fin[-1] in "12345" else fin

    rule = FINAL_2_MFA.get(base)
    if rule is None:
        return None
    glide, vowel, coda = rule
    mark = TONE_MARK[tone]

    out: list[str] = []
    if ini:
        mfa_ini = INITIAL_2_MFA.get(ini)
        if mfa_ini is None:
            return None
        out.append(mfa_ini)
    elif glide:
        out.append(glide)
        glide = ""

    out.append(vowel + mark)
    if coda:
        out.append(coda)
    return out


def word_to_entry(word: str) -> str | None:
    segs: list[str] = []
    for ch in word:
        if not HAN_RE.match(ch):
            return None
        s = char_to_segments(ch)
        if not s:
            return None
        segs.extend(s)
    return " ".join(segs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dict", type=Path, required=True, help="原始 MFA 词典")
    ap.add_argument("--extra-text", type=Path, required=True, help="语料文本，逐行一句")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    existing = set()
    total = 0
    for line in args.dict.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        existing.add(line.split("\t")[0])

    # 从语料里收集所有汉字，以及「缺失单字」
    corpus_chars: set[str] = set()
    for line in args.extra_text.read_text(encoding="utf-8").splitlines():
        corpus_chars.update(HAN_RE.findall(line))

    added = 0
    skipped: list[str] = []
    with args.output.open("w", encoding="utf-8", newline="\n") as out:
        for line in args.dict.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.write(line + "\n")
        for ch in sorted(corpus_chars):
            if ch in existing:
                continue
            entry = word_to_entry(ch)
            if entry is None:
                skipped.append(ch)
                continue
            out.write(f"{ch}\t0.99\t0.22\t1.0\t1.0\t{entry}\n")
            added += 1

    print(f"原词典 {total} 条，补充单字 {added} 条")
    if skipped:
        print(f"  无法生成 {len(skipped)} 个字: {''.join(skipped)}")


if __name__ == "__main__":
    main()
