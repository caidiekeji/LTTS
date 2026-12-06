# -*- coding: utf-8 -*-
"""
TextGrid -> build_alignment.py JSONL 转换器
================================================
MFA 输出 TextGrid（words / phones 两层），本项目需要的格式是每行一条 JSONL：

    {"utt_id": "...", "phones": [["DH", 0.03, 0.06], ...]}

关键映射：
1. MFA 用空白段（""）表示词间停顿 -> 项目用 <sp>
2. 项目的标点符号（, . ! ?）作为独立音素存在，MFA 不产出 -> 时长取 0
   但 build_alignment.py 要求 phones 数量与前端序列**完全相等**且符号逐一相同，
   所以标点必须补上，且总时长不能因此变化。

处理方式：标点符号插入到对应位置，时长记为 0（它本身就是无音频的符号）。
最后 durations_from_boundaries 会把帧数残差给最后一个音素，
因此 0 时长标点不会破坏总帧数守恒。

用法：
  python textgrid_to_jsonl.py --textgrid-dir <dir> --list <train.list> \
      --vocab phoneme2id.json --output alignment.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PUNCT = {",", ".", "!", "?", ":", "、", "。"}


def parse_textgrid(path: Path) -> dict[str, list[tuple[str, float, float]]]:
    """返回 {'words': [...], 'phones': [...]}，每项 (符号, 起点, 终点)"""
    text = path.read_text(encoding="utf-8")
    result: dict[str, list[tuple[str, float, float]]] = {}
    # 按 item 块切分
    blocks = re.split(r"\n\s*item \[\d+\]:", text)
    for block in blocks[1:]:
        m = re.search(r'name = "([^"]+)"', block)
        if not m:
            continue
        tier = m.group(1)
        pairs = re.findall(
            r"xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = \"([^\"]*)\"",
            block,
        )
        result[tier] = [(t, float(a), float(b)) for a, b, t in pairs]
    return result


def build_phone_list(
    tier_phones: list[tuple[str, float, float]],
    expected: list[str],
) -> list[list]:
    """把 MFA 音素序列与项目前端序列对齐。

    规则（双指针，单向推进，不回溯）：
    - MFA 空白段  <-> 项目 <sp>（词间停顿）：位置对应则交换边界
    - 项目标点（, . ! ?）：MFA 不产出，插入 0 时长，位置取前一个符号终点
    - 普通音素：符号必须逐一相同，否则报错

    注意：MFA 会吞掉部分词间停顿（连续词之间无空白段），
    此时给 <sp> 记 0 时长，避免破坏时间轴。
    """
    out: list[list] = []
    i = 0

    def prev_end() -> float:
        return out[-1][2] if out else 0.0

    for symbol in expected:
        if symbol == "<sp>":
            # 仅当 MFA 当前位置确实是空白段时才消费它
            if i < len(tier_phones) and tier_phones[i][0] == "":
                _, a, b = tier_phones[i]
                out.append(["<sp>", a, b])
                i += 1
            else:
                e = prev_end()
                out.append(["<sp>", e, e])
        elif symbol in PUNCT:
            e = prev_end()
            out.append([symbol, e, e])
        else:
            # 跳过 MFA 中此刻多余的空白段（其时长归入前一个 <sp> 之后）
            while i < len(tier_phones) and tier_phones[i][0] == "":
                i += 1
            if i >= len(tier_phones):
                raise ValueError(f"aligner ran out of phones before {symbol!r}")
            got, a, b = tier_phones[i]
            if got != symbol:
                raise ValueError(f"expected {symbol!r} but aligner gave {got!r}")
            out.append([symbol, a, b])
            i += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--textgrid-dir", type=Path, required=True)
    ap.add_argument("--list", type=Path, required=True, help="train.list")
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--frontend-root", type=Path, default=Path("."))
    args = ap.parse_args()

    import sys
    sys.path.insert(0, str(args.frontend_root))
    from my_tts.frontend import BilingualTextFrontend, PhonemeVocabulary

    frontend = BilingualTextFrontend(PhonemeVocabulary.load(args.vocab))

    # 读取清单：路径|音色|语种|文本
    texts: dict[str, str] = {}
    for line in args.list.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        p, _voice, _lang, text = line.split("|", 3)
        stem = Path(p).stem
        texts[stem] = text

    written = 0
    skipped: list[str] = []
    with args.output.open("w", encoding="utf-8", newline="\n") as fh:
        for utt, text in texts.items():
            tg = args.textgrid_dir / f"{utt}.TextGrid"
            if not tg.is_file():
                skipped.append(utt)
                continue
            tiers = parse_textgrid(tg)
            if "phones" not in tiers:
                skipped.append(utt)
                continue
            expected = list(frontend.process(text).phonemes)
            try:
                phones = build_phone_list(tiers["phones"], expected)
            except ValueError as e:
                print(f"  [跳过] {utt}: {e}")
                skipped.append(utt)
                continue
            fh.write(json.dumps({"utt_id": utt, "phones": phones},
                                ensure_ascii=False) + "\n")
            written += 1

    print(f"转换完成：{written} 条，跳过 {len(skipped)} 条")
    if skipped:
        print("  跳过示例:", skipped[:5])


if __name__ == "__main__":
    main()
