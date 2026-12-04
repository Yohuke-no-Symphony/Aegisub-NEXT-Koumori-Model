# 保留自动生成结果的终点吸附训练

> 当前可用模型为 `2026.10.25.14`，已按项目负责人的制作可用性确认记为 `passed`，安装在 `artifacts/model/`；上一版为 `.13`。本页保留训练阶段的技术说明与历史评估记录。日常添加样本、分析和训练请使用 [README 中的 PowerShell 工作流](../README.zh-CN.md)。

这轮继续使用人工校对 ASS 的原始制作时间轴，没有移动标签、筛掉困难真句或把未知区间当作负例。数据、缓存、检查点、实验和测试记录都放在本项目的 `artifacts/`。

## 训练结果与模型结构

父模型 `2026.10.25.1` 的终点同时参与生成分句和吸附。三组只训练终点投影的实验都改善了部分吸附，但不能同时守住全部分句指标；随后 18 个检查点的 72 个保守增量组合也全部被拒绝。因此新包明确分开两项用途：

- `model.onnx`：父模型原始文件，逐字节保留，负责自动生成字幕区间和置信度。
- `snap-model.onnx`：同一父图只替换终点投影的权重和偏置，负责起止点吸附。起点和覆盖概率逐值保留。
- `encoder.onnx`：两项用途共享同一个 Whisper-small 编码器，每个全局 1024 帧核心只执行一次。两张小图使用同一份本地特征与上下文。

模型清单使用 `schemaVersion: 3`、`architecture: "whisper-small-generation-snap-v1"`，共八个文件。新增 `snapModelFile` 和 `snapModelSha256`；文件缺失、损坏或契约错误会失败。新版 AegiNext 兼容 schema 1/2/3，旧版不能加载 schema 3。回滚旧桌面程序时也要恢复 schema 2 模型包。

最终候选 `2026.10.25.13` 使用 `.25.9` 的 epoch 1 权重，终点吸附阈值固定为 0.25。它仅训练了 **195 个终点投影参数**；分句阈值和所有非终点权重都保持父模型。`.25.12` 是同样数值模型的未发布中间导出；`.25.13` 补全了完成记录复用和验证异常隔离的工程闭环。

`.13` 在训练阶段通过事务发布安装，并归档在 `artifacts/models/2026.10.25.13/`；当前稳定目录已切换为人工确认可用的 `.14`，`.13` 保留在 `artifacts/model.previous/`。发布后重新发布同版本的检查返回 `changed: false`，没有重复轮换父包。仅切换本机实验模型，正式 release 资格没有改变。

| 同一七条 validation 的指标 | 父 `.25.1` | `.25.13` |
| --- | ---: | ---: |
| 生成区间 F1@50ms，按录音平均 | 24.3049% | 24.3049% |
| Mean IoU | 0.756227 | 0.756227 |
| 精确匹配生成句数量 | 419 | 419 |
| IoU 匹配真句数量 | 1,303 | 1,303 |
| 终点 raw precision | 34.5825% | 34.7498% |
| 终点 raw recall | 55.1299% | 56.8182% |
| 终点 raw F1 | 42.5031% | 43.1247% |
| 实际终点吸附精度 | 62.0178% | 62.7410% |
| 实际终点吸附覆盖 | 71.8750% | 72.7324% |
| 接受吸附后的恶化率 | 13.5786% | 13.2312% |

完整 CPU ORT 验证重算七条 validation 和两条已审核的训练录音。生成概率与父包完全相同，snap 的 coverage/start 概率完全相同；raw 八项、对白和演唱域、micro 召回、实际吸附、逐录音 IoU、全部审核反馈与严格排名门均通过。演唱覆盖只多两个相关探针，收益较小；这些扰动探针不能当成独立真实样本。

原训练来源有历史曝光，独立泛化字段与原评估报告保留原值。当前 `.14` 的 `qualityAcceptance.status=passed`、`method=project_owner_review`，记录项目负责人的可用性确认；模型权重和 `.13` 完全相同。

## 缓存和训练方式

`artifacts/end-head-cache/2026.10.25.1/` 保存 61 条 train/validation 录音的父模型融合特征、声学 logits 和完整父 logits，约 2.34 GB。缓存绑定音频、特征、上下文、父包、八个提取源码文件、shape/dtype 与 SHA；不含 test。相同输入重跑会核验并复用，来源或源码变更不能静默覆盖。

在真实训练窗口上先做能力检查，再训练两个独立 delta 张量。父模型不加入优化器；PIT 分配固定使用父输出，未知区域没有负标签，所有槽的真实终点附近均受保护。损失保留 Gaussian 边缘 BCE，增加局部定位约束、父模型正确响应保持与实际错误捕获盆地惩罚。采样继续使用原域/重叠加权和 2% 已审核训练反馈。

三组实验各运行六轮后早停，共 18 个检查点、87,534 次加权窗口抽样；不能因 loss 下降就发布。能力检查中选定 56 个训练终点的 50ms 匹配由 25 增至 41，只说明训练容量，最终升级仍取决于完整 validation 和部署验证。

使用当前冻结语料重新开展训练时，请换新的 run 名称：

```sh
./scripts/run.sh koumori ml prepare-end-head \
  --prepared artifacts/prepared/2026.10.23.1 \
  --context-root artifacts/context/whisper-small-v1 \
  --initial-context-package artifacts/models/2026.10.25.1 \
  --output artifacts/end-head-cache/2026.10.25.1 --device cpu

./scripts/run.sh koumori ml probe-end-head \
  --end-cache artifacts/end-head-cache/2026.10.25.1 \
  --prepared artifacts/prepared/2026.10.23.1 \
  --feedback-manifest artifacts/feedback/sentence-context-20261024.json \
  --output artifacts/experiments/new-end/capacity --device cpu

./scripts/run.sh koumori ml train-end-head \
  --end-cache artifacts/end-head-cache/2026.10.25.1 \
  --prepared artifacts/prepared/2026.10.23.1 \
  --context-root artifacts/context/whisper-small-v1 \
  --feedback-manifest artifacts/feedback/sentence-context-20261024.json \
  --capability-report artifacts/experiments/new-end/capacity/capacity-summary.json \
  --output artifacts/runs/new-end-run --version new-end-run \
  --objective localized --learning-rate 0.001 \
  --localization-weight 0.05 --capture-weight 0.05 --teacher-weight 0.25 \
  --epochs 16 --patience 6 --batch-size 32 --seed 29 --device cpu
```

`train-end-head` 继续按单图规则筛选，并保存所有 epoch，包括被拒绝者。为明确的终点检查点构造双用途包时，运行：

```sh
./scripts/run.sh koumori ml build-generation-snap \
  --end-cache artifacts/end-head-cache/2026.10.25.1 \
  --prepared artifacts/prepared/2026.10.23.1 \
  --checkpoint artifacts/runs/new-end-run/epochs/epoch-1.pt \
  --feedback-manifest artifacts/feedback/sentence-context-20261024.json \
  --output artifacts/runs/new-generation-snap --version new-generation-snap \
  --snap-end-threshold 0.25
```

这一步检查完成训练记录、源码快照、检查点 epoch/配置、完整模型与 delta 的精确一致性，然后导出并实际运行父图、生成图与吸附图。必须同时通过生成逐值保持、非终点逐值保持、概率容差和全部质量门。失败包隔离在 `rejected-package/`；成功也只产生候选，**不自动发布**。已完成目录的复用会交叉核验原生推理快照、全部产物 SHA、配置、指标、最终清单和报告，不重新推理或改写。

双用途包不能直接作为 `train-context` 或 `prepare-end-head` 的 schema 2 初始化包。该轮的明确训练父包继续使用不可变的 `artifacts/models/2026.10.25.1/`，避免用新的稳定目录冒充同一个父模型。新增样本后，需重新 prepare、生成匹配的上下文和父模型，再建立新缓存；旧缓存不会自动套用于变更语料。

## 原生复验和证据

下面命令从真实 validation PCM 重新提取特征和编码器输出，生成两张图的完整概率及整段、子区间、跨核心、媒体尾部的原生对照：

```sh
./scripts/run.sh koumori ml parity-generation-snap \
  --package artifacts/runs/2026.10.25.13/package \
  --end-cache artifacts/end-head-cache/2026.10.25.1 \
  --prepared artifacts/prepared/2026.10.23.1 \
  --output artifacts/tests/new-generation-snap-parity
```

合成 `generation_snap_fixture.create_generation_snap_contract_fixture` 使用公开的微型编码器和两张刻意不同的图，不依赖私有样本，可以在普通 checkout 中复核 C# 的用途路由。

实际验收：完整 ML 842 项、C# 核心 203 项、Desktop 项目打开/原生 PCM/缓存 9 项、Pester 模型包装 31 项均通过。ML 与原生两组测试没有跳过；Debug 构建 0 警告、0 错误。21 个真实 PCM 核心的训练缓存与重提取特征、上下文完全相同；PyTorch/ORT 的生成和吸附最大概率误差分别约 `7.75e-7`、`6.26e-7`，五种区间的 C# 对照也通过。单独 builder 回归曾有一次在测试汇总后原生退出 139，随后同一 25 项及完整 842 项均以退出码 0 重跑通过，未复现也未将原因归为已修复。

本机四线程 CPU 的 21 个核心测得共享编码器中位耗时约 292 ms/核心，新增 snap 图约 3.7 ms/核心；这是本机观测，包含冷核心，不代表 Windows 性能测量。

关键记录：

- `artifacts/experiments/end-head-20261025/matrix-plan.json`、`matrix-progress.json`：固定三组训练和完成状态。
- `artifacts/runs/2026.10.25.7/` 至 `.9/`：训练、全部 epoch、监督数据和拒绝记录。
- `artifacts/runs/2026.10.25.10/trust-region-summary.json`：18 个检查点 × 四档增量；504 次终点阈值、988 次 generation 实际检查，另外 4,484 组被必要条件剪枝，无完整合格候选。
- `artifacts/runs/2026.10.25.11/resolution-summary.json`：九档 generation 终点阈值；完整召回门拒绝。
- `artifacts/experiments/end-head-20261025/generation-snap-final-plan.json`：一个固定双用途假设，不能用单图失败结果冒充成功。
- `artifacts/runs/2026.10.25.13/selected-ort-comparison.json`、`ort-verification.json`、`generation-snap-summary.json`：最终部署图实际推理的全部门与指标。
- `artifacts/tests/generation-snap-20261025/native-parity/`：真实 PCM、两头完整概率、Python/C# 对照和原生证明。
- `artifacts/tests/generation-snap-20261025/native-commands.json`：原生测试的完整命令与环境。
- `artifacts/tests/generation-snap-20261025/ml-final.xml`、`core-v3.trx`、`desktop-v3.trx`、`publication.json`：最终回归和本机事务切换。

所有实验使用各自的源码快照。代码、参数、语料或父包有变化时，使用新的 run/version；不要覆盖旧检查点和已归档模型。
