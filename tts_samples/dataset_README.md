# TTS 训练数据集说明（中文 + 英文）

## 用途声明

本数据集为**内部学习与研究用途**，用于 TTS（语音合成）模型训练流程的实验与验证，不涉及商业使用。
音频由 Microsoft Edge TTS 引擎合成，**未使用任何真实人物声音样本**，不涉及声音克隆或人格权。

## 数据集总览

| 数据集 | 目录 | 条数 | 总时长 | 语言 |
|---|---|---|---|---|
| 中文 | `dataset_v3/` | 698 | 54.2 分 | zh-CN |
| 英文 | `dataset_en_v1/` | 约 900 | 约 60 分 | en-US |

**两套数据完全独立存放**，不混训。每个说话人只包含单一语言的样本。

## 音色配对表

中文音色与英文音色按气质配对，**训练时分别作为独立说话人使用**，不共享模型。

| 中文说话人 | 引擎音色 | 英文搭档 | 引擎音色 | 气质 |
|---|---|---|---|---|
| xiaoxiao_f | zh-CN-XiaoxiaoNeural | ava_f | en-US-AvaNeural | 温暖叙事 |
| xiaoyi_f | zh-CN-XiaoyiNeural | emma_f | en-US-EmmaNeural | 活泼明快 |
| yunxi_m | zh-CN-YunxiNeural | brian_m | en-US-BrianNeural | 阳光随和 |
| yunyang_m | zh-CN-YunyangNeural | christopher_m | en-US-ChristopherNeural | 专业播报 |
| yunjian_m | zh-CN-YunjianNeural | guy_m | en-US-GuyNeural | 激昂热情 |
| yunxia_m | zh-CN-YunxiaNeural | ana_f | en-US-AnaNeural | 少年（女声引擎） |

> 注：中文"云夏"（Yunxia）在引擎中为男声少年定位，英文侧对应角色的年轻音色 `en-US-AnaNeural` 是女声。若需全男声，可换成 `en-US-EricNeural`。

## 为什么分开而不是混训

1. **口音一致性**：中文音色朗读英文带中式口音，与英文原生音色的发音分布差异大，混在同一说话人下会让模型学到混乱的音素映射。
2. **评估清晰**：单语言说话人便于单独评估 CER / WER，问题定位更准。
3. **工程简单**：不需要处理跨语言音素集映射（中文拼音 vs 英语 ARPAbet/IPA）的对齐问题。

## 目录结构（两套一致）

```
dataset_en_v1/
├── wavs/
│   ├── ava_f_0001.wav          # 单句音频
│   ├── ava_f_0001.txt          # 整句文本（UTF-8）
│   ├── ava_f_0001.lab          # 字/词级序列（空格分隔，非整句）
│   └── ...
├── list/
│   ├── train.list              # 全量：路径|音色|语种|文本
│   ├── ava_f.list.txt          # 单音色分片
│   └── ...
├── metadata.csv                # name|text|text
└── durations.txt               # name|voice|duration|text
```

## 文本文件规范

| 项目 | 规范 | 说明 |
|---|---|---|
| 编码 | UTF-8，**无 BOM** | 有 BOM 时部分框架会把 `\ufeff` 读进第一个字 |
| 行尾 | **纯 LF** | CRLF 会让用 `split('\n')` 的框架把 `\r` 读入文本 |
| 文件末尾 | 保留单个 `\n` | 缺少末尾换行会导致最后一条记录被漏读 |
| txt 内容 | 整句文本 | 与清单中的文本字段逐字一致 |
| lab 内容 | 字/词级序列 | 中文按字、英文按词，空格分隔并去除标点 |

### txt 与 lab 的区别

```
# 中文
xiaoxiao_f_0001.txt : 夜色从楼群的缝隙里慢慢渗下来。
xiaoxiao_f_0001.lab : 夜 色 从 楼 群 的 缝 隙 里 慢 慢 渗 下 来

# 英文
ava_f_0001.txt : The night settled slowly over the city.
ava_f_0001.lab : the night settled slowly over the city
```

`.lab` 在语音工具链（MFA、Montreal Forced Aligner 等）中表示**待对齐的标注序列**，不是整句原文。放入整句文本会导致对齐工具解析失败。

## 音频规格

| 项目 | 值 |
|---|---|
| 采样率 | 24000 Hz |
| 声道 | 单声道 |
| 位深 | 16-bit PCM |
| 容器 | WAV |
| 单句时长 | 中文 1.5~8.8s；英文 2~15s |
| 语速 | rate = -5% |
| 音高 | pitch = +0Hz |
| 静音 | 首尾已裁切，留 30ms/100ms 余量 |

## 语料设计

### 中文（135 句）
8 个主题段落 + 20 条短句：夜色描写、科技说明、疑问祈使、数字专名、情感口语、日常对话、论述、自然季节。
数字统一中文读法（"二零二六年"），避免多音字歧义。

### 英文（152 句）
9 个主题段落 + 20 条短句：
1. 叙事描写
2. 技术说明
3. 疑问与祈使
4. 数字与专名
5. 情感对话
6. 日常对话
7. 论述推理
8. 自然季节
9. **最小对立组 / 音素专项**——覆盖 /θ/ /ð/ /ʃ/ /ʒ/ /r/ /l/ 等中文母语者难点音（thinks/third/theory、rather/rough、measure/precise、rural/road/river），这是英文训练语料中最有价值的部分。

## 使用方法

### GPT-SoVITS
```bash
# 中文
list: dataset_v3/list/xiaoxiao_f.list.txt
# 英文
list: dataset_en_v1/list/ava_f.list.txt
# 已是单句，可跳过切分步骤
```

### 合并使用
若要做多说话人模型，可直接拼接两份 train.list（音色字段已区分）。

## 生成脚本

| 脚本 | 作用 |
|---|---|
| `corpus.py` | 中文语料文本池 |
| `corpus_en.py` | 英文语料文本池 |
| `build_dataset.py` | 中文数据集生成（输出 dataset_v3） |
| `build_dataset_en.py` | 英文数据集生成（输出 dataset_en_v1） |
| `probe_bilingual.py` | 音色双语能力探测 |
| `fix_text_format.py` | 文本文件编码/行尾修复 |
| `validate_dataset.py` | 数据集合规性全量校验 |

重新生成（带断点续传，可中断重跑）：
```bash
C:/Users/lichuanjie/AppData/Local/Programs/Python/Python314/python.exe build_dataset.py
C:/Users/lichuanjie/AppData/Local/Programs/Python/Python314/python.exe build_dataset_en.py
# 生成后校验
C:/Users/lichuanjie/AppData/Local/Programs/Python/Python314/python.exe validate_dataset.py
```

## 校验结果

`validate_dataset.py` 对两套数据全量执行，检查编码、行尾、文件末尾、txt/lab 配套、文本一致性、lab 格式、音频规格：

| 数据集 | wav 数 | 编码 | 行尾 | 配套 | 文本一致 | lab 格式 | 规格 | 结论 |
|---|---|---|---|---|---|---|---|---|
| dataset_v3 | 698 | OK | OK | OK | OK | OK | OK | 通过 |
| dataset_en_v1 | 891 | OK | OK | OK | OK | OK | OK | 通过 |

## 格式合规性（能否直接训练）

**结论：24kHz 单声道 PCM16 WAV 符合训练标准，可直接用于模型训练。**

人声有效频带约 80Hz–8kHz，24kHz 采样的奈奎斯特频率为 12kHz，完整覆盖人声范围。多数开源 TTS 的原生采样率本身就是 22.05k 或 24k：

| 模型 | 原生采样率 | 本数据集可用性 |
|---|---|---|
| CosyVoice 2 | 24k | 完全匹配，零改动 |
| F5-TTS | 24k | 完全匹配 |
| IndexTTS2 | 22.05k / 24k | 匹配 |
| GPT-SoVITS | 32k / 48k | 需升采样（轻微损失） |
| FishSpeech | 44.1k | 需升采样 |
| VITS / Tacotron 系 | 22.05k | 匹配 |

44.1k / 48k 主要用于音乐与齿音细节保留，对人声 TTS 训练属过度配置，并非门槛。

## 已知限制

1. **数据量偏小**。每说话人约 10 分钟，够 zero-shot / 少样本微调，fine-tune 稳定音色建议 ≥1 小时。
2. **合成语音特征**。来源为 TTS 引擎而非真人，含引擎固有韵律模式，训出的模型会继承（偏"机器味"）。这是本数据集**最主要的限制**，与采样率无关。
3. **无情感标注**。默认叙述语气，无 styledegree 控制。
4. **高频有编码损失**。源头固定输出为 48kbps MP3（edge-tts 无码率参数可调），6kHz 以上频段被压缩，转 WAV 无法还原。属**音质折损**，不是格式不合规，不影响训练流程。
5. **英文短句下限 1.0s**。比中文宽，因英文短句（"Okay, no problem."）天然更短。
6. **英文语料无多说话人**。每个英文音色独立，不能跨音色混训。

## 授权说明

- 音频生成自 Microsoft Edge TTS，其服务条款限制将输出用于训练"竞争性语音模型"。本项目限内部学习与研究验证，不对外分发数据集、不发布模型产品。
- 文本为原创撰写，无版权问题。
- 商业用途请改用真人录制语料或授权明确的开源数据集（AISHELL-3、Emilia、Baker、LibriTTS 等）。
