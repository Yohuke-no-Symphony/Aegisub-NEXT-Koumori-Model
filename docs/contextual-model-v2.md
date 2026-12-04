# 离线上下文模型 v2

> 当前可用模型为 `2026.10.25.14`，已按项目负责人的制作可用性确认记为 `passed`，安装在 `artifacts/model/`；上一版为 `.13`。本页保留训练阶段的技术说明与历史评估记录。日常添加样本、分析和训练请使用 [README 中的 PowerShell 工作流](../README.zh-CN.md)。

本阶段由用户“执行全部”授权继续，目标同时覆盖自动打轴的整句连续性与 AI 粘滞的原始边缘候选。2026-10-25 已完成编码器、训练、联合校准、导出及 C# 推理验收，并将 `2026.10.25.1` 安装到本机 `artifacts/model/`。模型仍为本地实验包，独立质量状态保留 `not_met`。

## 模型与时间契约

固定使用官方多语言 Whisper-small 的音频编码器，代码版本 `openai-whisper==20250625`，源 revision `31243bad24cc746f07d4c8bfdd2d974872cb1803`。原始 checkpoint SHA-256 为 `9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794`，仅使用 `weights_only=True` 加载并校验所有 encoder 参数。包包含 MIT 许可证及摘要。

独立 FP32 encoder ONNX 实测为 352,711,281 字节，原始下载为 483,617,219 字节。它产生长上下文音频特征，融合头输出匿名槽的 coverage/start/end；目标仍是时间区间与边缘。

| 阶段 | 固定契约 |
| --- | --- |
| 媒体时钟 | 16 kHz mono float32，媒体时间零点不变 |
| 输出 core | 1024 个 10 ms 帧，begin 为 0、1024、2048…… |
| Encoder PCM | 480000 samples，起点 `begin * 160 - 158080`；媒体外补零 |
| Encoder 前端 | 周期 Hann 400，FFT 400，hop 160；chunk 内 reflect padding，丢弃最后 STFT 帧；80×3000 mel |
| Mel 数值 | 无功率归一化，`log10(max(power_mel, 1e-10))`，每个 chunk 整体 max−8 截断，`(x+4)/4` |
| Encoder 图 | `mel: [1,80,3000] → hidden: [1,1500,768]`，FP32 |
| Context | hidden 的 `[494:1006]`，转置为 `[1,768,512]`，FP32 |
| 原声学分支 | 原有 82 维、2048 帧输入和 512 帧左右上下文，独立数值契约 |
| 融合头 | 输入 `features: [1,82,2048]`、`context: [1,768,512]`；输出 `probabilities: [1,1024,slots,3]` |

原声学模型完整保留，默认冻结。上下文分支经 LayerNorm、投影和时序卷积后生成零初始化的 logits 残差。初始化时任意上下文输入下均与父模型逐值一致；训练逐步学习纠错。重叠槽、PIT、人工字幕和 known mask 保持原语义。

训练缓存与桌面部署统一使用导出的 ONNX Runtime CPU FP32 encoder。缓存采用 FP32，未引入半精度量化。这样能避免把 PyTorch/MPS 与 ORT 的不同隐藏特征混入训练和部署。

前端与来源依据：[OpenAI 音频前端](https://raw.githubusercontent.com/openai/whisper/31243bad24cc746f07d4c8bfdd2d974872cb1803/whisper/audio.py)、[OpenAI 模型实现](https://raw.githubusercontent.com/openai/whisper/31243bad24cc746f07d4c8bfdd2d974872cb1803/whisper/model.py)、[原始许可](https://github.com/openai/whisper#license)。

## 包、缓存与可恢复训练

Schema 2 的 `architecture` 固定为 `whisper-small-local-fusion-v1`。包共七个文件：

```text
manifest.json
model.onnx
frontend.json
decoder.json
encoder.onnx
encoder-frontend.json
WHISPER-LICENSE.txt
```

Manifest 包含每个 payload 的 SHA-256、双图输入输出名、完整 encoder 来源和训练身份。原始 encoder-info 作为 `encoderSource` 内嵌；本地发布和桌面 release 打包均只复制经校验的七个文件。Schema 1 继续使用原四文件实现，双向更换与回滚有单元测试。release 打包继续要求质量验收 `passed`，验证集实验不能自行获得该状态。

缓存目录为 `artifacts/context/whisper-small-v1/`。每条录音缓存形状是 `[ceil(frame_count/1024),768,512]`。缓存键绑定音频 SHA、帧数、原始 checkpoint SHA、encoder SHA、encoder frontend SHA、canonical grid、FP32 backend 与 ORT 版本。每个 core 写盘后更新原子 journal；恢复先校验已提交 core。完整 payload 再校验 SHA 和有限性，成功后才发布 metadata。

只提取原有 train/validation；test 不读取 PCM、不训练、不用于校准。最终 corpus 必须恰好覆盖全部 train/validation，原录音字段与标签逐值一致，顺序保持不变。易变耗时与 worker 信息放入单独 extraction-report，重跑不会仅因耗时变化而改变 corpus SHA。

训练入口与本轮命令记录如下。重训须指定新的 run/version；`.8` 的精确训练源码保存在其 snapshot，当前新增校准源码后不能用变化后的源码静默续训旧 run。

```sh
./scripts/run.sh --extra encoder python -m koumori.ml.speech_encoder \
  --output artifacts/context/whisper-small-v1/encoder-package

./scripts/run.sh --extra encoder python -m koumori.ml.context_features \
  --prepared artifacts/prepared/2026.10.23.1 \
  --output artifacts/context/whisper-small-v1

./scripts/run.sh --extra encoder koumori ml train-context \
  --prepared artifacts/prepared/2026.10.23.1 \
  --context-root artifacts/context/whisper-small-v1 \
  --initial-package artifacts/models/2026.10.24.1 \
  --output artifacts/runs/2026.10.24.8 --version 2026.10.24.8 \
  --epochs 24 --patience 12 --device mps \
  --replay-manifest artifacts/feedback/sentence-context-20261024.json \
  --replay-fraction 0.02 \
  --acceptance-manifest artifacts/feedback/sentence-context-20261024.json
```

具体 extraction CLI 选项以 `python -m koumori.ml.context_features --help` 为准。训练的 corpus、前端、编码器、初始权重、超参、源代码、replay 和 acceptance 清单均进入身份。恢复时验证配置摘要，并成对恢复最佳权重与 decoder；run 保存精确源码快照与每个 epoch 的状态。

候选必须同时满足：segment F1 和 IoU、start/end raw snap precision/recall/F1 均不低于父包，speech/singing 的分段 F1/IoU 不回退，且审核反馈中的整句、真实相邻句和 raw snap 检查通过。Generation 校准只使用 validation 上预声明的 75 组参数及原配置，snap 阈值固定继承。反馈是已暴露训练数据，单独记录，不能作为独立泛化证据。

## 已完成的工程证据

前端已对照官方实现。独立 encoder 对照覆盖三个 canonical core、静音、固定噪声、两份 train 与两份 dev。9 项的最高 full hidden 绝对误差为 0.011659，最高 RMS 为 `4.447e-5`，最低 cosine 为 `0.99999999964`。

初始严格逐元素 core 门在固定噪声中失败；完整误差分布显示少量归一化敏感元素偏差较大，RMS 与相对 RMS 很低。工程报告保留原始失败及后续决定：以 full max 0.02、RMS 1e-4、relative RMS 1e-4 和 cosine 0.9999999 分别检查隐藏特征，并统一训练/桌面 ORT backend。最终概率、分段与吸附验收仍有自己的严格检查，不能由隐藏特征平均指标替代。

C# 实际实现包含独立 400 点 mixed-radix FFT，严格双图 metadata、文件名和 SHA 校验，canonical PCM 读取、媒体外补零、两会话取消和释放。两端显式禁用 GELU approximation 和 ARM BF16 fastmath。

- 真实 Whisper 三个 core 的 C# 全量 mel 最大误差不高于 `2.956e-5`；context RMS 不高于 `3.504e-5`，cosine 不低于 `0.999999999767`。
- Synthetic encoder + 非零 context head 的全量概率最大误差为 `2.384e-6`，保持原 `1e-5 + 1e-4 relative` 门；短媒体与跨 core 的 4/435 个边缘位置、槽和分数一致。
- C# 核心回归 113 通过；Desktop v2 项目打开、native 与缓存相关 35 通过、零跳过，确认后台任务完成、进度到 1、文档未编辑及 Snap 偏好保持。
- 真正 Whisper encoder 与已训练非零工程 head 在完整 181 秒 validation 音频和独立 23 秒前缀上通过跨语言对照：21 个逐 core 的全量概率最大误差 `1.92225e-5`，均满足原 `1e-5 + 1e-4 relative` 门；5 个范围的全部 sample、slot、lane 一致，segment/boundary score 最大误差分别 `1.907e-6` / `1.356e-5`。两项测试通过、零跳过。该工程包不作为质量候选。
- 本阶段 ML 工程测试已记录于 `artifacts/tests/contextual-20261024/`；真实训练与最终 native 检查会更新独立报告。

在 5 个审核反馈窗口与 3 个普通训练窗口上，冻结父模型与编码器，仅训练纠错分支 100 步：loss `0.07422 → 0.01987`，下降 73.2%。当前句恢复为 `23.72–31.02`，下一句 `31.03–33.52`，旧长句 `170.18–175.98`；反例未跨句合并，当前句真实首尾保留且句内 raw 假峰为零。该实验是容量证明，明确 `release_candidate=false`，不代表正式训练质量。

## 运行记录

- `artifacts/context/whisper-small-v1/encoder-package/encoder-info.json`：来源、哈希、工程矩阵、大小和 CPU 时间。
- `artifacts/context/whisper-small-v1/extraction-report.json`：完整 train/validation 缓存提取记录。
- `artifacts/runs/context-engineering-overfit-20261024/`：仅用于容量和跨语言工程证明的 probe。
- `artifacts/runs/2026.10.24.8/`：正式融合训练 run；只有通过联合门槛才导出候选。
- 桌面仓库 `artifacts/tests/koumori-context-20261024/`：核心和 native/project-open 对照。

当前 stable 包是否切换由正式验证报告决定。Windows x64 实际机器和物理桌面的验收应分别记录，macOS CPU 测试不能代替它们。

## 2026.10.25.1：正式联合校准与本机安装结果

固定旧 snap 阈值的 `.8` 训练完成 12 个 epoch 后保留父包：新权重已能通过长句回归，部分分段和起点指标改善，但旧 end snap `0.4` 下召回不足。这个实验结果与源码快照保持原样。

新增 `contextual_calibration.py` 和 `calibrate-context` 命令，在独立版本中校准全部 12 个冻结 checkpoint。默认 snap grid 为 start `[.4,.45,.5,.55,.6]`、end `[.2,.25,.3,.35,.4,.45,.5]`；generation 仍是预声明 75 组加原配置。每条 edge 只在自己的 precision/recall/F1 与反馈 snap 门都可行时择优，然后联合复核完整反馈、八项全局门和 speech/singing 域门。decoder 的独立性使这个分解与联合穷举等价，测试验证了该条件。

```sh
./scripts/run.sh --extra encoder koumori ml calibrate-context \
  --prepared artifacts/prepared/2026.10.23.1 \
  --context-root artifacts/context/whisper-small-v1 \
  --initial-package artifacts/models/2026.10.24.1 \
  --source-run artifacts/runs/2026.10.24.8 \
  --output artifacts/runs/2026.10.25.1 --version 2026.10.25.1 \
  --acceptance-manifest artifacts/feedback/sentence-context-20261024.json
```

最终选择 epoch 5，模型 ID 为 `koumori-context-2026.10.25.1-s17-joint-calibrated`。generation coverage/start/end 为 `.7/.5/.5`，snap start/end 为 `.45/.3`。导出后使用实际 CPU ORT head 与相同 context 缓存，重算全部 7 条 validation 和 2 条审核 train 反馈；逐点概率、八门、域门及完整反馈均通过。

| 同一 7 条 validation，default profile | 父模型 2026.10.24.1 | 新模型 CPU ORT |
| --- | ---: | ---: |
| 按录音平均 Segment F1@50ms | 18.9198% | 24.3049% |
| Mean IoU | 0.744249 | 0.756227 |
| 全部 raw 起点峰 precision | 51.6722% | 59.6688% |
| 全部 raw 起点峰 recall | 71.6525% | 72.9589% |
| 全部 raw 起点峰 F1 | 60.0438% | 65.6480% |
| 全部 raw 终点峰 precision | 33.0604% | 34.5825% |
| 全部 raw 终点峰 recall | 55.0649% | 55.1299% |
| 全部 raw 终点峰 F1 | 41.3155% | 42.5031% |
| Speech Segment F1@50ms | 19.5931% | 24.5617% |
| Singing Segment F1@50ms | 21.7742% | 27.9006% |

Raw 峰指标统计已知区间的全部候选，包含远离真边缘的句内假峰，不等同于旧的近边缘扰动捕获率。终点 recall 只增加一个真实匹配（848→849，分母1540），余量较小；本轮没有将其写成终点能力的大幅提升。正式制作质量目标与独立测试验收仍未满足。

当前反馈句恢复为精确 `23.72–31.02` 一段，下一句为 `31.02–33.51`，旧长句为 `170.19–175.98`；相邻反例没有误合。当前句真实起止 snap 保留，句内 start/end 假峰均为零。它们是已暴露训练反馈，不是独立泛化样本。

最终验证结果：ML 320 项、C# 完整 core 114 项、真实逐 core 概率 1 项、Desktop 实际包原生集成 9 项、打包 Pester 10 项全部通过，以上套件均零跳过。C# 概率最大误差 `8.165836e-6`，保持原混合容差；FFmpeg 整段 PCM 和缓存窗口逐样本误差零，103 个边界位置、分数与 Python 完全一致。项目打开后台 task 成功、进度 1、文档不变，取消/恢复/一次 Undo 通过。

本地 publication 通过既有事务式 publisher 完成：当前 `artifacts/model/` 为新七文件包，历史副本为 `artifacts/models/2026.10.25.1/`，`artifacts/model.previous/` 为 `2026.10.24.1`。重复 publication 验证 `changed=false`。相同校准命令完成后会严格验证来源、checkpoint、snapshot、全部产物及 ORT 证明并直接复用；实测重复执行未重新导出或改变 manifest。

整包 355,363,357 字节。实际设置仍为 `Enabled=true`、`SnapEnabled=true`、最大 250 ms、目录 `artifacts/model`；本轮没有修改设置文件。新包需使用本次支持 schema 2 的桌面构建，Debug/Release 均已更新。

关键证据：

- `artifacts/runs/2026.10.25.1/calibration-summary.json`、`selected-ort-validation.json`、`selected-ort-feedback.json`、`ort-verification.json`。
- `artifacts/tests/contextual-20261025/final-native-parity/final-native-proof.json`：最终真实 C# 与 Desktop 验证及七文件哈希。
- `artifacts/tests/contextual-20261025/publication.json`、`publication-idempotence.json`：实际安装及回退目录。
- `artifacts/tests/contextual-20261025/sentence-feedback-comparison.png`：由真实 PCM 和报告生成的反馈回放图，不是 GUI 截图。

模型的 `qualityAcceptance=not_met` 与非独立性质继续保留，正式 release 入口仍拒绝此包。本轮未执行 Windows 实机或物理 GUI 人工制作验收，也没有提交代码。
