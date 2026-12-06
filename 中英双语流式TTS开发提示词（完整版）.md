# 中英双语流式TTS开发提示词（完整版）
## 主提示词
```
你是一位资深语音合成系统工程师。用 PyTorch + Python 开发一套从零训练、支持中英双语（含中英混读）和流式播放的TTS系统。
技术栈：
- 声学模型：FastSpeech2
- 声码器：HiFi-GAN（分块推理）
- 前端：中英混合文本切分 + G2P
- 服务：FastAPI + WebSocket 流式输出
- 硬指标：首包延迟 < 300ms，支持语言自动检测
代码要求：生产级质量、类型注解、模块解耦、YAML配置、先给设计再写码。
```
## 分阶段执行
### ① 项目结构
```
创建项目 my_tts/（configs/ data/ models/ utils/ scripts/）。
定义接口：TextFrontend（双语）、AcousticModel、StreamingVocoder、TTSPipeline。
TTSPipeline 提供 synthesize()（整句）和 stream_synthesize()（流式，返回chunk迭代器），共享模型权重。
```
### ② 双语文本前端
```
实现 TextFrontend：
1. 规范化：中文数字读法/全角转半角，英文符号读法
2. 语言检测：langdetect切分混合文本为语言片段序列，边界插入 <lang_switch>
3. G2P：中文 pypinyin→声母+韵母+声调；英文 g2p_en→ARPAbet
4. 共享音素表（~200项），保存 phoneme2id.json
TextSplitter：按标点切分文本流，无标点按30字强制切分，支持增量累积。
```
### ③ 数据与声学特征
```
TTSDataset：
- 重采样22050Hz，提取80维梅尔、时长、音高、能量，缓存npy
- 元数据含每条样本的语言标签序列
- 中英文语料联合训练，混合批处理
scripts/prepare_data.py 一次性预处理。
```
### ④ 双语声学模型
```
FastSpeech2：
- Embedding覆盖双语共享音素表
- 增加语言embedding（0=中文/1=英文/边界符），与音素embedding相加
- 编码器/解码器：Transformer + 时长/音高/能量预测器 + 后网络
StreamingVocoder（HiFi-GAN）：
- 按梅尔帧分块生成，重叠缓冲区+重叠相加消除拼接伪影
- reset() 清理句间状态
```
### ⑤ 训练
```
- 混合损失：mel L1 + duration/pitch/energy MSE，按语言分别统计日志
- Adam + Noam调度 + 混合精度 + 梯度裁剪
- 验证：MCD、F0 RMSE，中英分别评测
- 检查点 + TensorBoard
```
### ⑥ 流式服务
```
WebSocket /tts/stream：
- 握手：JSON告知采样率
- 收文本 → TextSplitter切句 → asyncio.Queue流水线（声学模型与声码器并行）
- chunk二进制帧：[seq 4B][is_final 1B][pcm_len 4B] + 16bit PCM
- 支持cancel取消，会话超时回收GPU
- 埋点统计各环节延迟
```
### ⑦ 客户端与测试
```
1. Python客户端：JitterBuffer（预缓冲2~3个chunk）+ 实时播放
2. scripts/benchmark_stream.py：压测中英混读，报告首包/P95延迟
3. 测试用例：纯中文、纯英文、中英混读三种场景
4. ONNX导出脚本
```
## 硬性约束（附加到末尾）
```
要求：
1. 流式与离线共用模型，分块边界平滑无爆音
2. 中英切换处韵律自然，语言边界符处理无突兀
3. 所有耗时环节打点，首包 < 300ms
4. 每阶段先输出设计说明和文件结构，确认后再写代码
```