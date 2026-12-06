# -*- coding: utf-8 -*-
"""
从真实 MFA 对齐结果生成 .alignment.json
================================================
与 build_alignment.py 语义完全一致，但自己实现，规避 shlex 在 Windows 下的引号问题。

核心约束（来自 my_tts.data.alignment.load_duration_alignment）：
1. 每个音素的帧数必须 > 0
2. 所有帧数之和必须精确等于 mel 帧数

MFA 的边界是真实声学对齐结果，不是均分。转换方式与 build_alignment.py 相同：
  帧数 = round(end*sr/hop) - round(start*sr/hop)
  最后把残差补给最后一个音素，保证总和精确。

对于 <sp> 和标点这类物理上无语音的符号，MFA 给出 0 时长：
  给它们 1 帧，并从前一个有时长的音素借 1 帧（不改变总帧数）。
  这是必要的妥协：项目的音素表把它们当合法音素，训练要求正时长。
  1 帧 = hop_length/sr ≈ 11.6ms，听感上等同于无音。
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--alignment-jsonl", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(args.root))
    from my_tts.data.alignment import load_duration_alignment
    from my_tts.data.features import AcousticFeatureExtractor, FeatureConfig
    from my_tts.frontend import BilingualTextFrontend, PhonemeVocabulary
    from my_tts.utils.config import load_config

    app_config = load_config(args.config)
    feature_config = FeatureConfig(**asdict(app_config.audio))
    extractor = AcousticFeatureExtractor(feature_config)
    frontend = BilingualTextFrontend(PhonemeVocabulary.load(args.vocab))

    # 读清单
    records = []
    for line in args.list.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        p, voice, lang, text = line.split("|", 3)
        records.append({"wav": Path(p), "text": text, "utt": Path(p).stem})
    if args.limit:
        records = records[: args.limit]

    # 读对齐
    alignments: dict[str, list[list]] = {}
    for line in args.alignment_jsonl.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        d = json.loads(line)
        alignments[d["utt_id"]] = d["phones"]

    written = 0
    failed: list[tuple[str, str]] = []
    sr = feature_config.sample_rate
    hop = feature_config.hop_length

    for rec in records:
        utt = rec["utt"]
        phones = alignments.get(utt)
        if phones is None:
            failed.append((utt, "no alignment"))
            continue
        try:
            mel_frames = extractor.extract_file(rec["wav"]).frames
            # 边界 -> 帧数
            frames = []
            for _sym, a, b in phones:
                begin = int(round(a * sr / hop))
                finish = int(round(b * sr / hop))
                frames.append(max(finish - begin, 0))
            residual = mel_frames - sum(frames)
            if frames:
                frames[-1] += residual
            # 保证每个音素 >=1 帧：从最长的音素借
            for i in range(len(frames) - 1, -1, -1):
                if frames[i] <= 0:
                    donor = max(range(len(frames)), key=lambda k: frames[k])
                    if frames[donor] > 1:
                        frames[donor] -= 1
                        frames[i] = 1
            if any(f <= 0 for f in frames):
                failed.append((utt, "cannot allocate positive durations"))
                continue
            assert sum(frames) == mel_frames, (sum(frames), mel_frames)

            payload = {"durations": frames, "phonemes": [p[0] for p in phones]}
            dest = rec["wav"].with_suffix(".alignment.json")
            # 用同一套校验器验证
            tmp = dest.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            load_duration_alignment(
                tmp,
                phoneme_count=len(payload["phonemes"]),
                mel_frames=mel_frames,
                phonemes=payload["phonemes"],
            )
            tmp.replace(dest)
            written += 1
        except Exception as e:
            failed.append((utt, f"{type(e).__name__}: {e}"))

    print(f"写入 {written} 个 alignment.json，失败 {len(failed)}")
    for u, r in failed[:10]:
        print(f"  [失败] {u}: {r}")


if __name__ == "__main__":
    main()
