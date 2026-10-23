# 2026-10-25 自动训练与模型筛选

本轮以实际安装的 `2026.10.25.1` 为基线，继续学习人工校对 ASS 的制作时间轴。所有训练、概率缓存、检查点与报告均保存在本项目 `artifacts/`；原始样本、gold、known mask、匿名重叠槽及来源划分不变。

## 固定数据与升级标准

使用 `artifacts/prepared/2026.10.23.1/` 的冻结语料和 `artifacts/context/whisper-small-v1/` 的 FP32 上下文缓存，训练集有 4,863 个窗口。每个采样 epoch 的抽样数等于全部训练窗口数，保留原有域/重叠加权采样与 2% 已审核训练反馈。验证集仍为七条录音；不读取 test 音频或特征。

当前数据的来源均存在历史曝光。验证回归改善不构成独立泛化验收，所有候选继续保留 `qualityAcceptance=not_met`，不自动获得正式发布资格。

候选必须同时满足下列固定条件：

1. 全局八项指标不下降：整句 F1@50ms、Mean IoU、起点与终点各自的全部 raw 峰 precision/recall/F1。对白和演唱的宏 F1、IoU 也不下降。
2. 全库、对白、演唱各自的准确句数量、gold 一致召回和 IoU 匹配 gold 数量不下降。
3. 相同八个非零扰动探针下，起点和终点实际吸附的 precision、coverage 不下降，接受后的恶化率不升；分别检查全库、对白、演唱。探针不是独立真实边缘。
4. 任何录音的 Mean IoU 最多下降 0.03，保存完整逐录音差异；已审核的整句、相邻真句和句内假吸附回归全部通过。
5. 排名严格提升；最终导出的真实 CPU ORT 概率满足原 `1e-5 + 1e-4 relative` 容差，并在完整 validation 与审核反馈上再次通过上述条件。

## 工程改动

`contextual_initialization.py` 从完整 schema 2 包恢复声学分支及上下文分支的全部 76 个张量。它检查六个 payload、模型契约、语料/前端/编码器身份及所有张量的 shape、dtype、有限性，不执行 pickle；编码器使用流式哈希。热启动仍需要显式声明匹配的 schema 1 声学祖先。初始化后用零输入、固定随机输入和真实训练窗口检查恢复模型与父 ONNX 的数值一致性。

共享的 `contextual_snap.py` 将有限 snap 网格放入训练每一轮的选择过程，再执行 generation 标定，避免仅因固定旧阈值而提前停止。权重、decoder、optimizer、RNG、配置和源码快照一起保存；新参数或源码需要新 run/version。

`candidate_comparison.py` 保存上述全面质量门的机器报告。选择基线是当前上下文模型，不能退回较弱的声学祖先。最终 ORT 校准同样执行全面比较。

新增的显式可选损失 `pit-sparse-boundary-regularization-v8` 保留原 weighted BCE、PIT 和原始 Gaussian 边缘标签，在 coverage 困难正例之外，对所有有效的句外、句内和空槽背景挖掘困难负例，并按目标质量归一化稀疏真实边缘的 BCE。只有实际存在的正负类别参与平均，强度由 `hard_weight` 控制；没有改写旧损失或默认目标。

## 有限实验矩阵

训练与最终校准分别位于 `artifacts/runs/<version>-training/` 和 `artifacts/runs/<version>/`。每组最多 12 轮、patience 8，均通过真实训练数据的 100 步过拟合检查后开始正式训练。

| 版本 | 实验 | seed | 上下文学习率 | 声学学习率 | hard weight |
| --- | --- | ---: | ---: | ---: | ---: |
| 2026.10.25.2 | 完整父模型低学习率续训，v4 | 17 | 1e-4 | 0 | 0.10 |
| 2026.10.25.3 | 减弱句内正则，v4 | 29 | 3e-4 | 0 | 0.03 |
| 2026.10.25.4 | 稀疏边缘正则，v8 | 43 | 1e-4 | 0 | 0.05 |
| 2026.10.25.5 | 前三组未升级时，低速联合微调，v4 | 17 | 1e-4 | 1e-5 | 0.03 |

机器计划、实际命令和恢复入口位于 `artifacts/experiments/optimization-20261025/`。例如新版本可按以下形式热启动：

```sh
./scripts/run.sh koumori ml train-context \
  --prepared artifacts/prepared/2026.10.23.1 \
  --context-root artifacts/context/whisper-small-v1 \
  --initial-package artifacts/models/2026.10.24.1 \
  --initial-context-package artifacts/models/2026.10.25.1 \
  --output artifacts/runs/new-context-run --version new-context-run \
  --learning-rate 1e-4 --local-learning-rate 0 --hard-weight 0.1 \
  --seed 17 --epochs 12 --patience 8 --device mps \
  --replay-manifest artifacts/feedback/sentence-context-20261024.json \
  --replay-fraction 0.02 \
  --acceptance-manifest artifacts/feedback/sentence-context-20261024.json \
  --calibrate-snap --guard-actual-quality
```

若主矩阵未选到全面合格升级，独立版本 `2026.10.25.6` 只对已保存、已验哈希的概率执行预登记的有限全门搜索：snap 必须先满足 raw、实际吸附与反馈门，再在原 generation 网格中选择全面可行组合。它不会重新训练、扩大网格、使用 test 或改变训练快照。

## 基线误差诊断

当前 `.25.1` 的 2,455 个终点峰只有 849 个在严格一对一 50ms 匹配中正确。1,606 个假峰中，793 个在真实句内、813 个在句外；只惩罚句内假峰会漏掉约一半错误来源。另有 385 个真实终点存在 50–250ms 的近峰，其中 255 个偏差仅为 50–100ms，说明定位精度也需要改善。

真实与错误终点的置信度分布重叠，单纯抬阈值会牺牲召回；对白和演唱的平均偏移方向相反，也不适合统一平移。完整诊断及统计口径见 `artifacts/experiments/optimization-20261025/baseline-edge-diagnostics.json`。

## 第一阶段结果与保留模型

四组训练均运行 8 轮后早停，共 32 个 epoch、155,616 次加权训练窗口抽样。每组的全部 8 个检查点均完成独立 CPU 概率校准，四组最终都保留父包，没有模型安装或发布。

| 版本 | 完成 epoch | 实际选择 |
| --- | ---: | --- |
| 2026.10.25.2 | 8 | 保留 `.25.1` |
| 2026.10.25.3 | 8 | 保留 `.25.1` |
| 2026.10.25.4 | 8 | 保留 `.25.1` |
| 2026.10.25.5 | 8 | 保留 `.25.1` |

`.25.6` 随后检查了全部 32 个检查点的 384 条边缘阈值观察。每个检查点都没有同时通过 raw 与实际吸附门的起终点阈值组合，因此 2,432 个后续 generation 配置按与 generation 无关的必要条件剪枝。实际 generation 全面比较为 0 次，新候选 ORT 导出验收也为 0 次；这些计数没有被写成已执行的 2,432 次生成或新模型验收。

独立 QA 重新核验了 1,030 份输入文件的完整 SHA、37 份完成产物、八份 train/calibration 源码快照，并独立重算了 64 条 raw 边缘统计；全部一致。已完成搜索重复执行仅验证复用，所有产物字节、mtime、大小和 inode 均不变。

稀疏边缘损失存在局部改善：`.25.4` epoch 5 的终点 raw precision/recall/F1 为 36.565%/55.844%/44.193%，高于父包的 34.582%/55.130%/42.503%。但整句与实际吸附未能同时改善。另一个只混合概率的结构探针保留父 coverage/start，仅使用 v8 终点，仍在全部 8 个检查点上失败；例如 epoch 3 的终点真匹配从 849 增至 885，演唱实际捕获却由 74.107% 降至 70.398%，恶化率由 15.755% 升至 15.902%。它没有导出为模型，也没有触发部署架构修改。

第一阶段结束时，`artifacts/model/` 保留 `koumori-context-2026.10.25.1-s17-joint-calibrated`，七个文件与原包完整 SHA 全部一致，manifest SHA 为 `f37ca0740def07516cf30da7281f50d8e6a076ff5994387afe9b70c9c23f189c`。该阶段没有读取 test 特征，质量状态为 `not_met`，没有执行新的 Windows 实机或人工 GUI 验收。后续终点专用训练、双用途模型与当前交付状态见 [保留自动生成结果的终点吸附训练](generation-snap-training.md) 和 README 的当前版本。

复现入口和证据：

- `artifacts/experiments/optimization-20261025/plan.json`、`run.py`、`progress.json`：固定矩阵、逐组命令和完成状态。
- `artifacts/experiments/optimization-20261025/decision.json`：最终判定、模型哈希、训练与筛选计数、冻结/交付源码身份。
- `artifacts/runs/2026.10.25.6/guarded-search-summary.json`、`selection-matrix.json`、`audits/`：完整筛选与拒绝记录。
- `scripts/guarded_context_search.py`：随源码维护的搜索入口；本轮精确脚本快照另留在实验目录，二者仅项目根目录计算层级不同。
- `artifacts/experiments/optimization-20261025/search-idempotence.json`：已完成搜索不重算、不改写的复核。
- `artifacts/experiments/optimization-20261025/end-channel-probe/`：通道专用结构假设及全部拒绝证据。

全部实验使用各自保存的冻结源码。训练和搜索结束后，交付代码另外修复了未指定可选反馈清单时的参数边界：无反馈 spec 时不再向全面比较 API 传入空反馈数组；本轮始终指定反馈清单，因此该修复不改变以上实验路径、模型或数值。新代码不能静默续训旧源码身份的 run，应使用新版本。

第一阶段当时的受影响 ML 套件 **456 项通过、0 失败、0 跳过**，报告为 `artifacts/tests/optimization-20261025/ml-final.xml`。Ruff 与 `git diff --check` 通过；桌面仓库在该阶段没有代码改动。该结果包含热启动真实 ONNX 恢复、损失梯度/掩码/PIT、联合选择、全面质量拒绝、最终 ORT 不可绕过质量门、断点身份和不依赖私有产物的有限搜索测试。
