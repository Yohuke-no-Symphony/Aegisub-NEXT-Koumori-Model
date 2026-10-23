# 整句连续性与 AI 粘滞优化 Checkpoint

更新日期：2026-10-24。

后续用户已明确“执行全部”，更大离线模型阶段已继续实施；最新实现和运行状态见 [离线上下文模型 v2](contextual-model-v2.md)。本页保留此前轻量模型实验的 Checkpoint 与拒绝发布原因。

用户已确认同时优化自动打轴分段与 AI 粘滞，允许更大的离线模型和更长分析时间，优先整句准确度。当前步骤完成训练工具和回归检查，**尚未产出可替换现用包的合格新模型**。

## 已核对的反馈

原始人工校对 ASS 中，“如果nano是体格健壮的大哥哥的话”是一整段 23.72–31.02 秒字幕。现用 `2026.10.24.1` 包生成：

- 23.71–25.53
- 25.53–26.81
- 26.81–28.63
- 29.10–31.03

该录音为 `rec_ec1481562ed964e2`，字幕为 `seg_cd41035ee6f3e420`，属于原有 train split。这是已暴露的训练反馈，不能作为独立泛化验收。原始人工字幕、重叠槽和已知覆盖没有改动。

自动打轴消费 decoder 的 segments；AI 粘滞消费原始 start/end peaks。只在 decoder 中合并 segments 不会自动修复粘滞候选，因此必须分别测量。

## 本步骤已实现

| 代码 | 职责 |
| --- | --- |
| `src/koumori/ml/initialization.py` | 从已训练 ONNX 严格恢复全部匹配参数；校验模型、前端、解码器及 corpus 身份，拒绝不完整或不安全的权重结构。 |
| `src/koumori/ml/model.py` | 增加句内假边缘、覆盖空洞的困难样本损失，以及冻结父模型的可信区域约束。旧 objective 身份继续保留。 |
| `src/koumori/ml/replay.py` | 只重放当前 corpus 中已有的 checked_gold 训练段，使用 IDs，不接受时间或标签覆盖；拒绝 validation/test、共享 held-out source group、重复 ID、未知覆盖及错误 corpus hash。 |
| `src/koumori/ml/evaluate.py` / `metrics.py` | 统计已知区域内全部 raw snap peaks，用 50 ms 一对一匹配计算 precision、recall、F1，覆盖远离真边缘的句内假峰。 |
| `src/koumori/ml/refinement_calibration.py` | 只在 validation 上比较父参数及预声明的 75 组 generation 阈值；保持 default 实际 snap 阈值，复用同一组模型概率。其它 profile 不参与这次调参。 |
| `src/koumori/ml/selection.py` | 同时约束 segment F1、IoU、两类 raw snap 的 precision/recall/F1；speech、singing 的分段 F1/IoU 也不得回退。 |
| `src/koumori/ml/refine.py` / `__main__.py` | 提供 `koumori ml refine`；记录不可变训练身份，保存和恢复成对的 best weights 与 decoder，合格才导出实验包。 |

`pit-confident-teacher-sentence-v7` 的教师保护只覆盖 `target >= 0.5 && teacher >= 0.5` 的正类和 `target == 0 && teacher <= 0.1` 的负类，且均受可信 mask 限制。soft-label 肩部与已被发布的中等置信度句内错误峰不再被当作可信背景锚定。教师输出不参与梯度，匿名槽先与原始目标进行 PIT 对齐；学生仍对完整新损失选择自己的匹配。

父包先通过零输入、随机输入和真实训练窗口的 PyTorch/ONNX 数值对照，再启动 refinement。训练目录不得覆盖 parent/prepared/frozen run；权重、超参、源代码、反馈清单或 corpus 身份变化要求使用新 run。

## 本轮验证与交付状态

`artifacts/runs/2026.10.24.7/` 使用父包 `artifacts/models/2026.10.24.1/`，固定 seed 17，8 epochs，完整训练窗口采样规模，learning rate `5e-5`，hard weight 1、teacher weight 10。反馈清单位于 `artifacts/feedback/sentence-fragmentation-20261024.json`；2% 是额外反馈混合分布的质量，其余 98% 保留原 domain/overlap 加权分布，并非每个 epoch 恰好有 2% 的抽样窗口属于反馈。

清单包含当前长句、相邻真实下一句、此前优化的长句，以及两句必须保持独立的反例。选中窗口仍监督窗口中的全部原始标签与 mask。运行只构造 train/validation 特征数据集；test 元数据用于排除 source-group 泄漏，没有加载 test 特征或执行冻结测试选型。

最终结果为 `parent_retained`，selected epoch 为 0，没有生成新 package：

- 原配置下，截图长句仍未完整恢复，并且开始位置侵入前一句。
- 72.50–74.50 与 74.50–78.44 两句反例，被该候选误合为 72.53–78.43。
- 其它此前实验曾将截图长句恢复为一个 segments，但整体分段与边缘指标回退，同样未发布。

因此不能把句段数量减少当作修复成功，也不能把 raw precision 改善等同于真边缘召回保持。

可复查的产物：

- `artifacts/runs/2026.10.24.7/configuration.json`：完整参数与父包身份。
- `artifacts/runs/2026.10.24.7/refinement-summary.json`：选择结论。
- `artifacts/runs/2026.10.24.7/calibration/epoch-*.json`：全部阈值观察及逐项指标。
- `artifacts/runs/2026.10.24.7/feedback-epoch-8.json`：父包与最终候选的反馈回放、句内 raw peaks。
- `artifacts/runs/2026.10.24.7/source-snapshot/`：该次训练的精确 ML 源码、依赖声明与反馈清单副本。
- `artifacts/tests/sentence-replay-20261024/`：本步骤测试与验证摘要。

ML 单元测试 217 项通过，Ruff 静态检查通过。本步骤没有新的端侧模型包，因此没有将这些测试表述为桌面实际使用、Windows 推理或新模型质量验收。

## 下一步骤：更强离线编码器的工程验证，待确认后实施

首选实验是多语言 Whisper-small 的 audio encoder，与现有 82 维、10 ms 声学分支融合，冻结编码器并训练 PIT 时序头。模型输出继续是匿名槽的 coverage/start/end；产品目标仍为时间区间与边缘。

官方配置为 12 层、768 维隐藏状态；音频前端使用 16 kHz、30 秒输入、10 ms mel 和 20 ms encoder 帧。Microsoft 提供了 encoder-only 的 ONNX 导出实现及 PyTorch/ORT 数值比较。这能支持工程可行性，**尚不能证明该编码器能提高本工程的 ASS 句界准确度**。[模型配置](https://huggingface.co/openai/whisper-small/blob/main/config.json)、[音频前端](https://raw.githubusercontent.com/openai/whisper/main/whisper/audio.py)、[独立编码器导出实现](https://raw.githubusercontent.com/microsoft/onnxruntime/main/onnxruntime/python/tools/transformers/models/whisper/whisper_encoder.py)。

按结构估算，独立 encoder 的 FP32 参数约 353 MB；最终 ONNX 体积、运行耗时与峰值内存尚未实测。正式来源必须固定 revision、SHA-256 和许可证；官方原始代码及权重为 MIT，不能混写不同转换来源的许可。[官方许可证说明](https://github.com/openai/whisper#license)。

执行位置与边界：

1. 在模型仓库新增独立 `speech_encoder.py` / `whisper_frontend.py`，负责来源校验、音频编码器导出、固定分块、前端及 CPU PyTorch/ORT 对照。当前前端的 82 维结果不能直接复用为 Whisper mel。
2. 使用合成音频和少量现有 train/dev 音频，记录静音、脉冲、短文件、头尾 padding、帧原点及资源指标。冻结 test 不用于编码器选型或前端调参。
3. 明确新包 schema，记录 encoder、融合头、两套前端、时间网格、分块规则、模型来源与哈希。旧包继续按原契约加载。现有 C# loader 严格校验 82/2048/1024，不能通过修改维度字段伪装兼容。
4. **只完成 encoder 工程验证后停在 Checkpoint**。该步不训练融合头、不替换现用包、不宣称碎裂问题已解决。
5. 工程验证确认后，再新增 `contextual_model.py` 以及 `data.py` / `dataset.py` / `export.py` 的显式 v2 路径，训练并对照完整分段、全部 raw snap、误合、短句、长句及重叠。通过后再实现 `AegiNext.Koumori` 的对应前端和推理后端，以及项目打开后台任务中的进度、取消、缓存支持。

分块采用全局固定时间原点。可先验证每个 30 秒窗口只消费中央 10.24 秒输出、两侧各 9.88 秒上下文的方案；这是待测方案，尚未冻结为契约。相邻窗口的隐藏状态不保证相同，禁止按照任意请求范围重切后混入同一缓存。10 ms 原声学分支负责保留精细边缘证据，20 ms 特征对齐方式也必须在训练和桌面一致。

跨平台共同基线为 ONNX Runtime CPU；macOS Apple Silicon、Windows x64 的实际速度、内存和取消延迟分别验收。MPS 训练不能证明 C# 会自动使用 Apple GPU/ANE；加速 provider 和模型优化放在数值正确性建立之后。
