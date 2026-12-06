# -*- coding: utf-8 -*-
"""中文 TextGrid -> alignment.jsonl（韵母内音段时长求和）

以「整句前端序列」为唯一基准
----------------------------
训练时真正喂给模型的是 BilingualTextFrontend 对**整句**的输出。整句处理
会保留标点（音素表里是独立音素），并且会按上下文确定多音字读音（如
「个」在整句里读 ge4 而非逐字的 ge5）。所以必须以整句序列为准，
逐字结果只能用来做辅助校验，不能作为基准。

对齐方式
--------
MFA 已用「逐字空格分隔」语料对齐，words 层每个词就是一个汉字，
时间边界与整句序列中的每个字一一对应。于是：

  1. 取某字在 words 层的时间区间 [wa, wb]
  2. 取该区间内 phones 层的音段序列（已去掉静音/空段）
  3. 该字在整句序列中的音素数 = n（1 或 2：可选的声母 + 整韵母）
     - n == 音段数：逐一对应
     - n == 2 但只有 1 段（如「日」的 ʐ̩ 合并了声母韵母）：
       声母记 0 时长，韵母覆盖整段
     - n == 1：整段归给这一个音素（各音段时长求和）

整韵母音素时长 = 该字所有韵母音段的 [首起点, 末终点] = 各段时长之和，
不是均分。

标点：在整句序列中位于字与字之间，MFA 不产出，时长记 0。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

# 项目音素表中属于标点/停顿的符号
PUNCT_SYMBOLS = set(",.!?、。:;'\"")

# 每个汉字在整句序列里占几个音素：声母（可选）+ 整韵母
# 由音素表结构决定：声母符号不带数字，韵母符号带调类数字
TONE_DIGITS = set("12345")


def is_final_symbol(sym: str) -> bool:
    """韵母/成音节符号：以调类数字结尾"""
    return len(sym) > 1 and sym[-1] in TONE_DIGITS and sym[-2].isalpha()


def parse_textgrid(path: Path) -> dict[str, list[tuple[str, float, float]]]:
    text = path.read_text(encoding="utf-8")
    tiers: dict[str, list[tuple[str, float, float]]] = {}
    for block in re.split(r"\n\s*item \[\d+\]:", text)[1:]:
        m = re.search(r'name = "([^"]+)"', block)
        if not m:
            continue
        pairs = re.findall(
            r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "([^"]*)"', block
        )
        tiers[m.group(1)] = [(t, float(a), float(b)) for a, b, t in pairs]
    return tiers


def group_expected(expected: list[str], n_chars: int) -> list[list[str]]:
    """把整句音素序列按汉字分组。

    规则：遇到「不带调类数字」的符号视为声母，它与后面紧跟的韵母同属一个字；
    遇到「带调类数字」的符号则该字结束。标点自成一组但不计入汉字数。
    """
    groups: list[list[str]] = []
    buf: list[str] = []
    for sym in expected:
        if sym in PUNCT_SYMBOLS:
            if buf:
                groups.append(buf)
                buf = []
            groups.append([sym])
            continue
        buf.append(sym)
        if is_final_symbol(sym):
            groups.append(buf)
            buf = []
    if buf:
        groups.append(buf)

    han_groups = [g for g in groups if not (len(g) == 1 and g[0] in PUNCT_SYMBOLS)]
    if len(han_groups) != n_chars:
        raise ValueError(f"整句分组得 {len(han_groups)} 个字，文本有 {n_chars} 个汉字")
    return groups


def convert(utt: str, text: str, fe, tg_path: Path) -> tuple[list[list], list[str], int]:
    tiers = parse_textgrid(tg_path)
    words = [(w, a, b) for w, a, b in tiers.get("words", []) if w.strip()]
    all_phones = [
        p for p in tiers.get("phones", []) if p[0].strip() and p[2] - p[1] > 1e-6
    ]

    expected = list(fe.process(text).phonemes)
    n_chars = sum(1 for ch in text if HAN_RE.match(ch))
    groups = group_expected(expected, n_chars)

    if len(words) != n_chars:
        raise ValueError(f"词数 {len(words)} != 汉字数 {n_chars}")

    out: list[list] = []
    prev_end = 0.0
    notes: list[str] = []
    merged_count = [0]
    wi = 0

    for g in groups:
        # 标点组：0 时长
        if len(g) == 1 and g[0] in PUNCT_SYMBOLS:
            out.append([g[0], prev_end, prev_end])
            continue

        w, wa, wb = words[wi]
        wi += 1
        segs = [p for p in all_phones if p[1] >= wa - 1e-3 and p[2] <= wb + 1e-3]

        if not segs:
            notes.append(f"{w}: 无音段")
            for sym in g:
                out.append([sym, wa, wa])
            prev_end = wa
            continue

        if len(g) == len(segs):
            for sym, (_, a, b) in zip(g, segs):
                out.append([sym, a, b])
            prev_end = segs[-1][2]
        elif len(g) == 2 and len(segs) == 1:
            # 声母与韵母在 MFA 中合并为一段（如「日」= ʐ̩）：
            # 声母记 0 时长，韵母覆盖整段
            _, a, b = segs[0]
            out.append([g[0], a, a])
            out.append([g[1], a, b])
            prev_end = b
            notes.append(f"{w}: 声母无独立音段，记 0 时长")
        elif len(g) == 1:
            out.append([g[0], segs[0][1], segs[-1][2]])
            prev_end = segs[-1][2]
        else:
            # 声母占首段，韵母占其余各段 —— 这正是「韵母内音段时长求和」：
            # 韵母在 MFA 里被拆成多段（如 ong = u + ŋ），项目按一个整韵母符号处理，
            # 所以把这几段的时间并起来，而不是均分。
            _, a, b = segs[0]
            out.append([g[0], a, b])
            out.append([g[1], segs[1][1], segs[-1][2]])
            prev_end = segs[-1][2]
            merged_count[0] += 1

    return out, notes, merged_count[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--textgrid-dir", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--project-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.project_root))
    from my_tts.frontend import BilingualTextFrontend, PhonemeVocabulary

    fe = BilingualTextFrontend(PhonemeVocabulary.load(args.vocab))
    meta = json.loads(args.meta.read_text(encoding="utf-8"))

    ok = 0
    failed: list[tuple[str, str]] = []
    warn_total = 0
    merged_total = 0
    with args.output.open("w", encoding="utf-8", newline="\n") as fh:
        for item in meta:
            utt = item["utt_id"]
            tg = args.textgrid_dir / f"{utt}.TextGrid"
            if not tg.is_file():
                failed.append((utt, "无 TextGrid"))
                continue
            try:
                phones, notes, merged = convert(utt, item["text"], fe, tg)
            except Exception as e:  # noqa: BLE001
                failed.append((utt, f"{type(e).__name__}: {e}"))
                continue
            warn_total += len(notes)
            merged_total += merged
            fh.write(json.dumps({"utt_id": utt, "phones": phones}, ensure_ascii=False) + "\n")
            ok += 1

    print(f"成功 {ok} 条，失败 {len(failed)} 条")
    print(f"  韵母音段求和（正常）: {merged_total} 个字")
    print(f"  需注意（无音段/合并）: {warn_total} 处")
    for u, r in failed[:15]:
        print(f"  ✗ {u}: {r}")


if __name__ == "__main__":
    main()
