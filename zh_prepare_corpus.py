# -*- coding: utf-8 -*-
"""准备中文 MFA 语料目录（逐字空格分隔）。

为什么逐字分隔
--------------
MFA 默认用 pkuseg 分词，遇到 pkuseg 不认识的词（如「街灯」「湿漉漉」）
就判为 OOV，输出单个 spn 占位符，该词内所有字失去音素级时长。
逐字空格分隔后，MFA 把每个汉字当成一个词，OOV 只会落在单字上，
而单字已由 build_zh_lexicon.py 补齐，spn 归零。

用法：
  python zh_prepare_corpus.py --src <dataset 目录> --out <语料目录> [--limit N]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="dataset_v3 目录")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="每个音色最多几条，0=全部")
    args = ap.parse_args()

    corpus = args.out / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)

    rows = (args.src / "list/train.list").read_text(encoding="utf-8").splitlines()
    per_voice: dict[str, int] = {}
    meta: list[dict] = []
    copied = 0

    for line in rows:
        if not line.strip():
            continue
        wav_path, voice, lang, text = line.split("|", 3)
        if args.limit:
            n = per_voice.get(voice, 0)
            if n >= args.limit:
                continue
            per_voice[voice] = n + 1
        wav = Path(wav_path)
        if not wav.is_file():
            continue
        stem = wav.stem
        shutil.copy2(wav, corpus / f"{stem}.wav")
        # 每字之间一个空格；MFA 用 --no_tokenization 直接按空格切词
        chars = HAN_RE.findall(text)
        (corpus / f"{stem}.txt").write_text(
            " ".join(chars) + "\n", encoding="utf-8", newline="\n"
        )
        meta.append({"utt_id": stem, "voice": voice, "lang": lang, "text": text})
        copied += 1

    (args.out / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # 供 build_zh_lexicon.py 补词典用
    with (args.out / "all_text.txt").open("w", encoding="utf-8", newline="\n") as fh:
        for m in meta:
            fh.write(m["text"] + "\n")

    print(f"准备完成：{copied} 条")


if __name__ == "__main__":
    main()
