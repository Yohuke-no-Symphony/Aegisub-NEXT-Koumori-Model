# 自动打轴增量训练与工程回归

[English](generation-refinement.md)

本流程仅更新自动打轴的上下文和融合分支。当前双模型包提供解码参数、声学前端、冻结编码器和手工吸附模型。所有实验输出写入单独目录，命令不会安装或发布模型。

## 在训练管理工具中登记基准

本地配置位于 Git 忽略的 `data/`。请把示例版本替换为实际目录名，把 `<sha256>` 替换为完整的 64 位小写十六进制摘要。

- `generation.json` 指定当前已通过验收的 `artifacts/model`。摘要取自其中的 `manifest.json` 原始字节。`previous` 对应 `artifacts/prepared` 下的历史数据，`acoustic` 和 `parent` 分别对应 `artifacts/models` 下两代父包。`exclude` 可填用于工程回归的录音 ID 或完整媒体摘要。
- `quarantine.json` 示例为 `{"schema_version":1,"items":[{"video_sha256":"<sha256>","reason":"音轨与字幕剪辑不同"}]}`。源文件保留，分析、特征准备、分段导出和训练会排除隔离素材。历史语料仍用于身份校验。只有明确隔离的媒体允许从新版清单缺席，关联来源也会受到保护。
- `training-sources.json` 示例为 `{"schema_version":1,"media_sha256":["<sha256>"]}`。所列媒体及其同源组固定用于训练。独立留出组不足、与受保护来源重叠或与历史留出划分冲突时，工具会拒绝相应的划分或增量审计。

```json
{
  "schema_version": 1,
  "baseline": "accepted-v1",
  "manifest_sha256": "<sha256>",
  "previous": "historical-corpus",
  "acoustic": "acoustic-v1",
  "parent": "context-v1",
  "exclude": []
}
```

在新版本特征准备完成后，运行 `pwsh ./tools.ps1 -Target Cli -ToolArgs check-baseline --version trial-01`。检查读取正式包和上游权重的校验信息，生成 `artifacts/experiments/trial-01-generation/split-audit.json`。无需训练或提取上下文。结果中的 `holdout_candidates` 剔除了工程保留来源和前代训练、验证用过的来源，仍需独立验收。若要训练，先运行同版本 `context`，再执行 `refine`，每组支持 1 至 12 轮。输出位于 `artifacts/runs/trial-01-generation`，由用户单独验收。

## 复现一次受控实验

在仓库根目录激活项目 Python 环境。下面是 2026 年 12 月 13 日使用的本机数据布局，媒体、缓存和权重不随仓库提供。示例用 POSIX shell 续行，PowerShell 可将每条命令合并为一行。没有 Metal 的机器可用 `--device cpu`。重复运行需指定新输出路径，内容一致的审计清单可以复用。

```sh
python -m koumori.ml audit-splits \
  --previous artifacts/prepared/2026.10.23.1 --prepared artifacts/prepared/2026.12.12.1 \
  --exclude rec_ec1481562ed964e2 --exclude rec_e3d20ec6d7b9718d \
  --exclude rec_b233e1dc2568ba8f --exclude rec_3d7d96f5429ad2cb \
  --exclude rec_3b8a1b48e84c4a20 --exclude rec_435d036032621a6e \
  --output artifacts/experiments/generation-20261213/split-audit.json

python scripts/compare_generation_baselines.py \
  --previous artifacts/prepared/2026.10.23.1 --prepared artifacts/prepared/2026.12.12.1 \
  --context-root artifacts/context/2026.12.12.1 \
  --audit artifacts/experiments/generation-20261213/split-audit.json \
  --package artifacts/model --package artifacts/runs/2026.12.12.1/package \
  --package artifacts/runs/2026.12.12.1-context/package \
  --output artifacts/experiments/generation-20261213/baselines.json

python -m koumori.ml refine-generation \
  --previous artifacts/prepared/2026.10.23.1 --prepared artifacts/prepared/2026.12.12.1 \
  --context-root artifacts/context/2026.12.12.1 \
  --audit artifacts/experiments/generation-20261213/split-audit.json \
  --acoustic artifacts/models/2026.10.24.1 --parent artifacts/models/2026.10.25.1 \
  --deployed artifacts/model --device mps --epoch-samples 2048 --epochs 12 \
  --output artifacts/runs/2026.12.13.2-generation

python -m koumori.ml build-generation-candidate \
  --run artifacts/runs/2026.12.13.2-generation --previous-context artifacts/context/whisper-small-v1 \
  --feedback-manifest artifacts/feedback/sentence-context-20261024.json \
  --version 2026.12.13.2 --output artifacts/experiments/generation-20261213/verification-paired
```

- 审计按媒体 SHA、音频 SHA 和两版已核对的同源组建立联合分组。除已登记隔离项外，新清单应覆盖全部旧媒体，重新编码的同源片段需先完成音频指纹核对。重复传入 `--exclude` 可使用录音 ID 或完整媒体 SHA，排除整个来源组。替换语料时应按新验收集更新这些参数。
- 旧、新两版共同训练的来源构成对照组。当前采样器在对白、演唱、混合各自的历史配额内引入新增录音，保留未知类型的原抽样。2026 年 12 月 13 日的历史实验仅引入新增对白。两版划分不一致的历史来源不参与训练和开发验证。全部新验证录音仅在固定模型的历史回归中计分，另列旧训练曝光记录。工程轴仅在预测冻结后用于评分。
- 恢复 schema 1 声学祖先和 schema 2 生成权重时，仍按旧语料校验，验证生成图与现用 schema 3 一致。新版原始特征允许均值与标准差变化，归一化沿用父模型参数。只有已校区域及精确结束帧参与监督。禁止使用测试特征做选型。
- B1 为历史对白对照，B2 引入新增对白，C1 使用稀疏边缘损失，C2 增加可信父模型监督。后面三组复用同一采样序列。层内保留重叠加权，按来源窗口数平方根折减重复来源，给困难样本分配 10% 的额外采样权重。每轮抽取 2,048 个窗口，批量 8，学习率 0.00005。每组训练前执行 100 步过拟合检查。连续 6 轮没有合格提升时停止。
- 仅当种子 17 出现合格胜者时，才追加种子 29、43。三个种子均需通过开发验证。生成 F1 和平均 IoU 按全体、对白、演唱分别保护，单条录音 IoU 最大允许下降 0.03，另检查累计匹配、实际吸附和人工反例。
- 选择冻结后，用 CPU ONNX 对全部历史验证录音及旧版人工反例重新推理，与 PyTorch 逐帧对照。容差为绝对 1e-5、相对 1e-4。旧版人工核对过的新版测试来源仅在明确排除的工程回归中使用，报告记录交集，读取旧版反馈缓存。任何失败均保留正式模型。只有验证通过才在输出目录保留 `package/`，其独立验收状态仍为 `not_met`。

## 盲生成和逐句评测

```sh
python -m koumori.ml compare-generation \
  --package artifacts/model --package artifacts/runs/2026.12.12.1-context/package \
  --audio clip.f32 --reference editorial.json --audio clip.f32 --reference acoustic.json \
  --output artifacts/experiments/clip-comparison
```

输入为 16 kHz 单声道 float32 WAV 或小端 `.f32`。每个 `--audio` 对应同序的一个 `--reference`，参考为同一时间原点的秒数数组，例如 `[{"start":0.58,"end":2.1}]`。可对同一份音频传入不同参考。首包为对照。所有预测、概率及哈希均先冻结，之后才读取参考。相同 PCM 的评分单列。

打开输出目录中的 HTML 对比起止偏差和拆分、合并、漏检原因。±250 ms 双端命中要求同一候选同时命中首尾，一对一匹配。F1@50 ms 包含多余候选的影响。工程字幕可能省略背景发言，间隙内的人声需另行核对。D1 在同一份概率上评估有外侧边缘支持的 200–600 ms 句内空洞、弱尾和内部换句，保留竞争声部和独立短句，仅作离线实验。

## 2026 年 12 月 13 日的结果

25 条新增录音的 1,026 个标注全部属于对白。六条工程同源录音隔离后，训练池从 45 条增加到 65 条，净增 841 句。验证池中只有一个独立的演唱来源。四组各执行 6 轮，最佳开发结果均未超过现用模型。

| 模型 | 五条开发 F1@50 ms | 九条历史回归 F1@50 ms |
|---|---:|---:|
| 正式 2026.10.25.14 | 31.65% | 35.64% |
| 12 月 12 日声学候选 | 24.21% | 25.95% |
| 12 月 12 日上下文候选 | 27.66% | 33.01% |
| C2 第 1 轮，仅用于诊断 | 30.67% | 34.80% |

D1 对正式模型的开发 F1 无改善。保留正式模型和默认解码配置。后续需要按独立来源补充演唱、持续伴奏、换气和重叠人声，并在训练前单独保留对白、演唱和混合场景的盲测来源。
