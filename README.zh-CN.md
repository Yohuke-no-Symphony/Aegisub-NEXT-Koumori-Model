<p align="center">
  <img src="docs/assets/koumori-icon.png" width="112" alt="AegiNext Koumori 图标" />
</p>

<h1 align="center">AegiNext Koumori</h1>

<p align="center">AegiNext 的音频自动打轴与时间线吸附模型</p>

<p align="center">
  <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#1-准备环境">准备环境</a> ·
  <a href="#3-分析与一键训练">训练模型</a> ·
  <a href="#5-在-aeginext-试用接受与安装">在 AegiNext 中使用</a>
</p>

使用人工校对 ASS 和对应视频音轨，训练 AegiNext 的自动打轴与时间线吸附模型。模型学习样本原有的制作时间轴，保留断句、留白和重叠；输出时间区间，不识别字幕文字。

当前可用模型：**2026.10.25.14，已接受**。模型目录为 `artifacts/model/`，上一版本保存在 `artifacts/model.previous/`。支持 Windows x64 和 macOS Apple Silicon。

## 1. 准备环境

先安装 **PowerShell 7.2+、uv、FFmpeg**，确保 `pwsh`、`uv`、`ffmpeg`、`ffprobe` 可以在终端运行。以下命令在 Windows 和 macOS 使用相同写法。

```powershell
# 安装项目锁定的 Python 3.12、训练及 Whisper 编码器依赖。
pwsh ./scripts/koumori.ps1 Setup

# 查看数据目录、已登记样本数量和当前模型。
pwsh ./scripts/koumori.ps1 Status
```

Python 环境、下载、包缓存和临时文件分别放在项目的 `.venv/`、`.tools/`、`.cache/`；语料和训练产物保存在 `data/`、`artifacts/`。首次准备 Whisper 编码器需要下载预训练权重，之后复用本地副本。

所有脚本参数中的相对路径都以**项目根目录**解析，不依赖启动脚本时的工作目录。`configs/corpus.json` 内的源路径继续相对配置文件目录解析。

## 2. 添加已校样本

准备一个视频和它对应的已校 ASS，可以先放进 `data/incoming/`。推荐通过登记命令导入，让工具完成复制、统一命名、哈希和清单更新。

### 通过导入 Skill 添加

仓库在项目级目录 [`.agents/skills/aeginext-koumori-import/`](.agents/skills/aeginext-koumori-import/SKILL.md) 提供导入 Skill。Codex 在本项目中会自动发现，无需另行安装到用户目录，可以直接描述样本和已校范围：

```text
$aeginext-koumori-import 导入 data/incoming/片段.mp4 和同名 ASS，
标题是“片段标题”，类型为讲话，整段已人工校对。
```

Skill 调用同一个 `AddSample`，不会自动启动训练。只校对了部分内容时，提供区间或区间 JSON；修订已有 ASS 时明确说明替换旧稿。

成员获取包含 `.agents/skills/` 的完整项目后即可使用。Codex 会自动检测 Skill 变更；若列表没有刷新，重启 Codex。只有需要在多个项目中共用时，才另行安装到用户级的 `~/.agents/skills/`。

### 通过 Terminal.Gui 工具添加

需要额外安装 **.NET 10 SDK**。在交互式终端中运行：

```powershell
pwsh ./scripts/sample-import.ps1

# 也可以先填入文件路径，再在表单中确认覆盖范围并执行导入。
pwsh ./scripts/sample-import.ps1 `
  -Video 'data/incoming/片段.mp4' -Ass 'data/incoming/片段.ass'
```

终端界面提供文件选择、视频与 ASS 路径、标题、讲话/演唱类型、全片或部分已校声明、修订选项，以及实时日志与取消。选择单个文件时，会查找同目录唯一同名的配对文件。覆盖范围默认未声明，明确选择后才能导入。

也可以粘贴路径；将文件拖入终端时，由终端把路径写入当前输入框。它是终端工具，需要在 Terminal、iTerm2 或 Windows Terminal 等终端内运行。

```powershell
# 只构建。
pwsh ./scripts/sample-import.ps1 Build

# 发布给已安装 .NET 10 Runtime 的成员，不附带整个运行时。
pwsh ./scripts/sample-import.ps1 Publish -RuntimeIdentifier win-x64
pwsh ./scripts/sample-import.ps1 Publish -RuntimeIdentifier osx-arm64
```

发布目录为 `artifacts/tools/sample-import/<平台>/build-<ID>/`。在终端启动其中的 `koumori-sample-import.exe`（Windows）或 `./koumori-sample-import`（macOS）；工具位于项目外时，加 `--project <项目根目录>`。成员仍需具有本项目和前面的 PowerShell、uv、FFmpeg 环境，日志写入项目内的 `artifacts/sample-import/logs/`。打包目标只提供 Windows x64 与 macOS Apple Silicon。

下面的命令行方式也可以直接使用。

### 整段已经校对

```powershell
pwsh ./scripts/koumori.ps1 AddSample `
  -Video 'data/incoming/片段.mp4' `
  -Ass 'data/incoming/片段.ass' `
  -Title '片段标题' `
  -Domain speech `
  -FullyChecked
```

`-Domain speech` 表示讲话，演唱使用 `singing`。两者混合可填 `mixed`，不确定可省略，工具保留逐句样式推断；明确指定 `speech` 或 `singing` 会用于该录音的训练标签。

工具会生成下面的一一对应结构，原输入文件保留：

```text
data/source/nano/片段标题/
  nano_<视频SHA256前12位>.mp4
  nano_<视频SHA256前12位>.ass
```

同时更新 `data/source-manifest.json`，保留源 ASS、文件身份与覆盖范围。ASS 中的媒体引用会更新为新文件名，字幕事件和时间轴保持原样。重复导入同一内容会复用，不会多收一份视频。

### 只有部分区间已经校对

把已校区间保存为 JSON，单位为秒。区间必须位于视频实际时长内：

```json
[
  {"start": 0.0, "end": 60.0},
  {"start": 90.0, "end": 150.0}
]
```

例如保存到 `data/incoming/checked-ranges.json`，导入时改用：

```powershell
pwsh ./scripts/koumori.ps1 AddSample `
  -Video 'data/incoming/片段.mp4' `
  -Ass 'data/incoming/片段.ass' `
  -Title '片段标题' `
  -Domain mixed `
  -CheckedRanges 'data/incoming/checked-ranges.json'
```

未登记为已校的区间会保留为未知，不会作为“没有字幕”的负标签。

### 修订已有 ASS

对同一个视频提供新版 ASS，并加 `-ReplaceAss`；仍需明确已校覆盖。旧稿、旧覆盖和来源记录会归档。

```powershell
pwsh ./scripts/koumori.ps1 AddSample `
  -Video 'data/incoming/片段.mp4' `
  -Ass 'data/incoming/片段-新版.ass' `
  -Title '片段标题' `
  -Domain speech `
  -FullyChecked -ReplaceAss
```

不要只把新文件塞进 `data/source/`。该目录中的每一对文件都必须已登记，孤立、重复、未登记或哈希不符的文件会使数据检查失败。

## 3. 分析与一键训练

每次增加样本、修改 ASS 或调整训练参数时，使用一个**新的版本名**：

```powershell
$version = 'dataset-001'

# 检查配对、媒体、ASS、已校覆盖，查看数据统计。
pwsh ./scripts/koumori.ps1 Analyze -Version $version

# 先看将要执行的步骤，不创建目录，也不启动训练。
pwsh ./scripts/koumori.ps1 Build -Version $version -WhatIf

# 一键执行数据准备、基础训练、上下文准备和上下文训练。
pwsh ./scripts/koumori.ps1 Build -Version $version
```

`Analyze` 可以检查少量样本，不会划分集合或提取音轨。`Build` 会依次完成：

1. 检查源文件和已校覆盖。
2. 提取对齐视频零点的 16 kHz 单声道音轨，执行同源指纹审计，再划分训练、校验、测试集。
3. 计算语谱能量、波形能量和谱变化特征；归一化统计仅来自训练集。
4. 用真实训练窗口做 100 步容量检查，然后训练多个种子，按校验集选择基础模型并导出候选。
5. 准备经过验证的 Whisper-small 编码器，为 train/validation 提取上下文。
6. 使用同一批新数据的基础模型训练上下文分支，输出到 `artifacts/runs/<版本>-context/`。

默认训练三个种子，最多 80 轮，连续 10 轮未改进则早停。上下文训练默认最多 12 轮、patience 8。设备自动选择 CUDA、MPS 或 CPU；需要固定设备时使用 `-Device cpu`、`mps` 或 `cuda`。

```powershell
pwsh ./scripts/koumori.ps1 Build -Version 'dataset-002' `
  -Device mps -Seeds '17,29,43' -Epochs 80 -Patience 10 -BatchSize 8
```

默认配置需要至少 **11 个独立来源组**才能完成训练/校验/测试划分。已有语料可以直接追加样本；从空数据集开始时，可先用 `AddSample` 和 `Analyze` 积累并检查样本。同一录音的多个切片会在指纹审计后合并为同源组。

训练只使用 train/validation，测试集不参与选择。训练候选不会自动替换当前模型。上下文分支未选出更优结果时，`contextual-summary.json` 会记录 `parent_retained`，基础候选仍保留。

## 4. 单独运行某一步

```powershell
$version = 'dataset-001'

# 完整的数据划分、音轨与 82 维特征准备。
pwsh ./scripts/koumori.ps1 Prepare -Version $version

# 基础模型：容量检查 → 多种子训练 → ONNX 候选。
pwsh ./scripts/koumori.ps1 Train -Version $version

# 准备同一版本的 Whisper 上下文。
pwsh ./scripts/koumori.ps1 Context -Version $version

# 基础模型来自 BaseVersion；新上下文模型使用独立的 Version。
pwsh ./scripts/koumori.ps1 TrainContext `
  -BaseVersion $version -Version "$version-context"
```

新增数据后应从 `Prepare` 开始，重新计算声学特征和训练集归一化参数。旧模型包绑定旧语料，不能直接充当新数据的训练父包；`Build` 和上面的 `BaseVersion` 约定会使用同一批新数据训练出的基础模型。经过验证的固定 Whisper 编码器可以跨语料复用。

中断后可用相同命令继续；版本内的输入、参数和训练源码必须保持一致。需要变更时使用新版本，保留旧检查点。

## 5. 在 AegiNext 试用、接受与安装

训练完成后，先查看 `artifacts/runs/<版本>/validation.json` 或上下文版本的 `contextual-summary.json`。候选包目录为：

- 基础模型：`artifacts/runs/<版本>/package/`。
- 上下文模型：`artifacts/runs/<版本>-context/package/`，仅在上下文训练选出候选时存在。

可以先在 AegiNext 的自动打轴设置中选择候选目录试听和复核。确认制作效果可用后，执行：

```powershell
pwsh ./scripts/koumori.ps1 Accept `
  -Package 'artifacts/runs/dataset-001-context/package' `
  -Version 'dataset-001-approved' `
  -Reason '已试听并复核讲话和演唱片段，满足当前制作需要'
```

`Accept` 会记录你的可用性确认，创建独立的已接受版本，校验并归档到 `artifacts/models/<接受版本>/`，再安装到 `artifacts/model/`。模型权重和解码参数保持原样，原训练与评估记录继续保留。上一个模型自动放进 `artifacts/model.previous/`，失败会回滚。

安装已有的已接受版本时使用：

```powershell
pwsh ./scripts/koumori.ps1 Install -Package 'artifacts/models/dataset-001-approved'
pwsh ./scripts/koumori.ps1 Status
```

AegiNext 设置中的模型目录固定为本项目的 **`artifacts/model/`**，以后训练和换版无需修改设置路径：

1. 在“自动打轴”设置页启用模型。
2. 时间线工具栏打开“模型吸附”，拖动起止点使用候选边缘。
3. 从“字幕 → 自动打轴…”打开窗口，分析当前媒体、复核候选，再添加字幕轴。

启用后，打开含音轨的项目会在后台准备分析结果，任务中心可查看进度。当前 `2026.10.25.14` 为八文件 schema 3 包：`model.onnx` 负责生成，`snap-model.onnx` 负责吸附，共用 Whisper 编码器；需使用支持 schema 3 的 AegiNext 构建。

## 目录速查

| 路径 | 内容 |
| --- | --- |
| `configs/corpus.json` | 源路径、来源分组与划分参数 |
| `data/source/nano/` | 已登记、同名配对的视频和 ASS |
| `data/source-manifest.json` | 配对、哈希、来源与已校/未知范围 |
| `data/source-provenance/` | 导入原稿和修订的可追溯副本 |
| `.agents/skills/aeginext-koumori-import/` | 随项目自动发现的样本导入 Skill |
| `tools/Koumori.SampleImport/` | Terminal.Gui 终端导入工具 |
| `artifacts/sample-import/logs/` | 终端工具的导入日志 |
| `artifacts/tools/sample-import/` | Windows x64 / macOS arm64 终端发布产物 |
| `artifacts/analyses/<版本>/` | 快速数据分析报告 |
| `artifacts/corpora/<版本>/` | 完整数据审计、划分清单和对齐 PCM |
| `artifacts/prepared/<版本>/` | 声学特征和训练集归一化参数 |
| `artifacts/context/<版本>/` | 固定编码器和 train/validation 上下文缓存 |
| `artifacts/runs/<版本>/` | 配置、断点、校验报告和候选模型 |
| `artifacts/model/` | 当前安装的模型 |
| `artifacts/model.previous/` | 上一模型 |
| `artifacts/models/<版本>/` | 已归档的不可变模型版本 |

## 进阶命令与说明

所有任务支持 `-WhatIf` 预览。更多底层命令可以通过 PowerShell 本地环境入口运行：

```powershell
pwsh ./scripts/run.ps1 koumori ml --help
pwsh ./scripts/run.ps1 python -m koumori.data.register --help
pwsh ./scripts/run.ps1 pytest
```

- [自动打轴增量训练与工程回归](docs/generation-refinement.zh-CN.md)介绍如何隔离同源素材、冻结吸附模型、复现四组训练与导出校验。
- [终点专用训练与双用途模型](docs/generation-snap-training.md)：固定生成图、终点训练及原生对照。
- [上下文模型结构](docs/contextual-model-v2.md)：Whisper 编码器与声学分支的融合方式。
- [训练优化记录](docs/training-optimization-20261025.md)、[历史模型与结果](docs/model-history.md)：以往实验、指标与验证记录。
