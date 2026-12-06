# -*- coding: utf-8 -*-
"""中文 MFA 音段 -> 项目整韵母音素 的映射与时长合并。

核心思路
--------
MFA 把韵母拆成音段序列（an -> a + n, ai -> a + j, uei -> w + ej），
项目前端把整个韵母（含声调）当成**一个**音素符号（an4, ai2, uei3）。

所以对齐不能一一对应，只能：
  1. 在 MFA 音段序列上按字切分，得到每个字的音段区间
  2. 每个字的音段序列 = 声母音段 + 韵母音段序列
  3. 把韵母音段序列**全部时长相加**，得到该整韵母音素的起止时间

声调判定
--------
MFA 把声调符号挂在一个音段上（通常是韵腹），因此从该字任一音段的后缀
即可读出调类：˥=1, ˧˥=2, ˨˩˦=3, ˥˩=4, ˩=5（轻声）

本脚本先从词典反推「韵母 -> 音段集合」的对照，再据实际对齐结果匹配。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

TONE_SUFFIXES = (("˨˩˦", "3"), ("˧˥", "2"), ("˥˩", "4"), ("˥", "1"), ("˩", "5"))

# MFA 声母音素 -> 项目声母音素（依据词典统计的主映射）
INITIAL_MAP = {
    "p": "b", "pʰ": "p", "pʲ": "b", "pʷ": "b",
    "m": "m", "mʲ": "m",
    "f": "f",
    "t": "d", "tʰ": "t", "tʲ": "d", "tʷ": "d",
    "n": "n", "n̩": "n", "ɲ": "n",
    "l": "l", "ʎ": "l",
    "k": "g", "kʰ": "k", "kʷ": "g",
    # 拼音 h 在 MFA 里是 x / xʷ；拼音 x 是 ɕ / ɕʷ
    "x": "h", "xʷ": "h",
    "ɕ": "x", "ɕʷ": "x",
    "tɕ": "j", "tɕʷ": "j",
    "tɕʰ": "q",
    "ts": "z", "tsʰ": "c",
    "ʈʂ": "zh", "ʈʂʰ": "ch",
    "ʂ": "sh", "ʐ": "r",
    "ɻ": "r",
    "s": "s",
}

# MFA 韵母音段序列 -> 项目韵母基（无声调）
# 用 frozenset 不好，因为顺序有意义；用 tuple，并允许介音可选
FINAL_PATTERNS: list[tuple[tuple[str, ...], str]] = [
    # 单韵母
    (("a",), "a"),
    (("o",), "o"),
    (("e",), "e"),
    (("ə",), "en"),          # 注意：ə 单独出现实为 e 的变体，需按上下文区分
    (("i",), "i"),
    (("u",), "u"),
    (("y",), "v"),
    (("z̩",), "i"),          # 舌尖前 资思词 -> 项目写作 i
    (("ʐ̩",), "i"),          # 舌尖后 知吃诗 -> 项目写作 i
    # 复韵母
    (("aj",), "ai"),
    (("ej",), "ei"),
    (("aw",), "ao"),
    (("ow",), "ou"),
    (("o", "ɻ"), "er"),
    (("ə", "ɻ"), "er"),
    # 鼻韵母
    (("a", "n"), "an"),
    (("ə", "n"), "en"),
    (("a", "ŋ"), "ang"),
    (("o", "ŋ"), "eng"),     # eng 的元音在 MFA 里是 o
    (("i", "n"), "in"),
    (("i", "ŋ"), "ing"),
    (("u", "ŋ"), "ong"),
    (("y", "n"), "vn"),
    (("ŋ̍",), "ng"),
    (("m̩",), "m"),
    # 带介音
    (("j", "a"), "ia"),
    (("j", "e"), "ie"),
    (("j", "aw"), "iao"),
    (("j", "ow"), "iou"),
    (("j", "u", "ŋ"), "iong"),
    (("j", "e", "n"), "ian"),
    (("j", "a", "ŋ"), "iang"),
    (("w", "a"), "ua"),
    (("w", "o"), "uo"),
    (("w", "aj"), "uai"),
    (("w", "ej"), "uei"),
    (("w", "a", "n"), "uan"),
    (("w", "ə", "n"), "uen"),
    (("w", "a", "ŋ"), "uang"),
    (("w", "ə", "ŋ"), "ueng"),
    (("ɥ", "e"), "ve"),
    (("ɥ", "e", "n"), "van"),
    (("e", "n"), "ian"),      # ian 常省略介音 -> 需按版权音素区分
    (("a", "n"), "uan"),
]

# 组装匹配器：按长度降序，避免短模式抢先
_ORDERED = sorted(FINAL_PATTERNS, key=lambda kv: -len(kv[0]))


def strip_tone(phone: str) -> tuple[str, str | None]:
    """去掉声调后缀，返回 (基础符号, 调类)

    兼容两种写法：
      MFA 国际音标：e˥˩ -> ('e', '4')   声调是组合附加符号
      项目数字调类：ie4 -> ('ie', '4')  声调是末尾阿拉伯数字
    声母（zh / sh / b ...）无后缀，原样返回。
    """
    for suffix, tone in TONE_SUFFIXES:
        if phone.endswith(suffix):
            return phone[: -len(suffix)], tone
    # 项目音素表的数字调类：a1 / ie4 / uei3 / e5
    if len(phone) > 1 and phone[-1] in "12345" and phone[-2].isalpha():
        return phone[:-1], phone[-1]
    return phone, None


@dataclass(frozen=True)
class Syllable:
    """一个音节（字）在 MFA 中的切分结果"""
    initial_phone: str | None    # MFA 声母音段（可能为 None，零声母）
    final_phones: tuple[str, ...]  # MFA 韵母音段序列
    tone: str | None
    start: float
    end: float


def split_syllable(phones: list[tuple[str, float, float]],
                   expected_initial: str,
                   expected_final: str,
                   expected_tone: str) -> Syllable:
    """把一个字的 MFA 音段序列拆成 声母 + 韵母序列。

    expected_* 来自项目前端（pypinyin），用于消歧。
    """
    if not phones:
        raise ValueError("该字没有 MFA 音段")

    start = phones[0][1]
    end = phones[-1][2]

    # 找声调：任一音段带后缀即有
    tone = expected_tone
    for p, _, _ in phones:
        _, t = strip_tone(p)
        if t:
            tone = t
            break

    # 声母候选：MFA 首音段若映射到项目声母，且与 expected_initial 一致
    initial = None
    rest = list(phones)
    if expected_initial:
        first = strip_tone(phones[0][0])[0]
        mapped = INITIAL_MAP.get(first)
        if mapped == expected_initial:
            initial = phones[0][0]
            rest = phones[1:]

    if not rest:
        raise ValueError(f"声母之后没有韵母音段（expected_final={expected_final}）")

    return Syllable(
        initial_phone=initial,
        final_phones=tuple(p for p, _, _ in rest),
        tone=tone,
        start=start,
        end=end,
    )
