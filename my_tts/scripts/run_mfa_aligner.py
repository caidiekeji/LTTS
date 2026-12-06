#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aligner 适配器：给 build_alignment.py 的 --aligner-cmd 调用
================================================
build_alignment.py 约定：
  --aligner-cmd "命令 {input_dir} {output_file}"
  命令需读取 input_dir/aligner_inputs 下的内容，产出 JSONL 到 output_file

本适配器不自己对齐，而是**搬运已有的真实对齐结果**（由 MFA 生成并已转为 JSONL）。
它只做一件事：把预生成的 alignment.jsonl 复制到 output_file。

为什么这样设计：
build_alignment.py 的重活（mel帧数、边界->帧数转换、校验）它自己会做，
这里只需提供 phone 边界的真实来源，避免重复实现。

用法（由 build_alignment.py 调用）：
  python run_mfa_aligner.py --prebuilt <alignment.jsonl> --input-dir <dir> --output <file>
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prebuilt", type=Path, required=True)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    if not args.prebuilt.is_file():
        print(f"prebuilt alignment not found: {args.prebuilt}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.prebuilt, args.output)
    count = sum(1 for l in args.output.read_text(encoding="utf-8").split("\n") if l.strip())
    print(f"aligner adapter: copied {count} alignments -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
