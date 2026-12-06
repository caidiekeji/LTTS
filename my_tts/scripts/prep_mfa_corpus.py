# -*- coding: utf-8 -*-
"""
准备 MFA 语料目录：把 wav 与对应文本拷贝/写入统一格式
MFA 要求 语料目录/文件名.wav + 文件名.txt（或.lab）
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lang", default="EN")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    missing = 0
    for line in args.list.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        p, _voice, lg, text = line.split("|", 3)
        if args.lang and lg != args.lang:
            continue
        src = Path(p)
        if not src.is_file():
            missing += 1
            continue
        stem = src.stem
        dst_wav = args.out_dir / f"{stem}.wav"
        if not dst_wav.exists():
            shutil.copyfile(src, dst_wav)
        (args.out_dir / f"{stem}.txt").write_text(text + "\n", encoding="utf-8")
        n += 1
    print(f"准备完成: {n} 条 (缺失音频 {missing}) -> {args.out_dir}")


if __name__ == "__main__":
    main()
