# -*- coding: utf-8 -*-
"""准备中文 MFA 语料目录 + 探测 MFA 输出音素序列。

只用少量样本先验证映射可行性，确认后再全量跑。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(r"F:/LTTS")
SRC = ROOT / "tts_samples/dataset_v3"
OUT = ROOT / "align_zh"

# 复制的样本数（每个音色前 N 条），先小规模验证
PER_VOICE = 8


def main() -> None:
    corpus = OUT / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)

    rows = (SRC / "list/train.list").read_text(encoding="utf-8").splitlines()
    per_voice: dict[str, int] = {}
    copied: list[str] = []
    meta: list[dict] = []

    for line in rows:
        if not line.strip():
            continue
        wav_path, voice, lang, text = line.split("|", 3)
        stem = Path(wav_path).stem
        n = per_voice.get(voice, 0)
        if n >= PER_VOICE:
            continue
        per_voice[voice] = n + 1
        wav = Path(wav_path)
        if not wav.is_file():
            continue
        shutil.copy2(wav, corpus / f"{stem}.wav")
        # 纯文本，UTF-8 无 BOM，结尾单换行
        (corpus / f"{stem}.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
        copied.append(stem)
        meta.append({"utt_id": stem, "voice": voice, "lang": lang, "text": text})

    (OUT / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"准备完成：{len(copied)} 条（每音色 {PER_VOICE} 条）")
    print("示例:", copied[:3])


if __name__ == "__main__":
    main()
