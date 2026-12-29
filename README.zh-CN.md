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

使用人工校对 ASS 和对应音频或视频音轨，训练 AegiNext 的自动打轴与时间线吸附模型。模型学习样本原有的制作时间轴，保留断句、留白和重叠；输出时间区间，不识别字幕文字。

当前可用模型：**2026.10.25.14，已接受**。模型目录为 `artifacts/model/`，上一版本保存在 `artifacts/model.previous/`。支持 Windows x64 和 macOS Apple Silicon。

使用**人声识别**时请先看[配套模型与安装说明](#人声识别)。自动打轴与吸附可以单独使用 Koumori，人声识别还需要 Nemotron 3、CAM++ 和 SOND + SV。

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

准备一份视频或音频（MP4、MKV、MOV、M4V、M4A、MP3、WAV、FLAC）和对应的已校 ASS，可以先放进 `data/incoming/`。推荐通过登记命令导入，让工具完成复制、统一命名、哈希和清单更新。

### 通过导入 Skill 添加

仓库在项目级目录 [`.agents/skills/aeginext-koumori-import/`](.agents/skills/aeginext-koumori-import/SKILL.md) 提供导入 Skill。Codex 在本项目中会自动发现，无需另行安装到用户目录，可以直接描述样本和已校范围：

```text
$aeginext-koumori-import 导入 data/incoming/片段.mp4 和同名 ASS，
标题是“片段标题”，类型为讲话，整段已人工校对。
```

Skill 调用同一个 `AddSample`，不会自动启动训练。只校对了部分内容时，提供区间或区间 JSON；修订已有 ASS 时明确说明替换旧稿。

成员获取包含 `.agents/skills/` 的完整项目后即可使用。Codex 会自动检测 Skill 变更；若列表没有刷新，重启 Codex。只有需要在多个项目中共用时，才另行安装到用户级的 `~/.agents/skills/`。

### 桌面、终端和命令行

安装 **.NET 10 SDK**，从项目根目录运行。第一条命令构建两个应用，第二条启动 Avalonia 桌面，第三条打开 Terminal.Gui 终端，第四条显示非交互命令帮助。

```powershell
pwsh ./tools.ps1 Build -Target All
pwsh ./tools.ps1
pwsh ./tools.ps1 Run -Target Cli
pwsh ./tools.ps1 Run -Target Cli -ToolArgs --help
```

[解决方案](tools/AegiNext.Koumori.Tools.sln) 中的 Desktop 和 Cli 共用 Core。两端都调用项目的 PowerShell 和 Python 工作流。打开应用只读取当前素材、报告和任务。训练和安装分别执行。

1. **导入素材**。选择媒体和已校 ASS。单独选择一个文件时，工具会寻找同目录唯一同名的配对文件。确认全片已校或提供区间 JSON。成片、单独音频和视频内的指定音轨都能登记。音轨索引使用 `ffprobe` 的绝对流编号，留空时新素材使用首条音轨。ASS 仍引用旧文件时，先确认所选媒体与字幕轴一致，再勾选替代原引用。此选项不会重排字幕。
2. **映射模板**。扫描字幕，按样式、角色名字段和特效字段核对示例与数量。未映射的组合默认待复核。选中组合，填写训练角色、语言、人声类型及用途，点击「写入草稿」，再点「保存到本机」。选择「另存为」可以导出 JSON。两端都会显示匹配结果和待配对译文。
3. **素材分析**。创建新版本。可在「任务与日志」查看文件核对、媒体检查、字幕分析和累计待复核行数。报告支持按标题、字幕路径和校对状态筛选。选中素材可检查具体问题、载入复核并修订。修订需显式允许更新和声明校对范围。重新分析时使用新版本。
4. **准备与训练**。在当前报告点击「为此版本准备特征」，再在训练页选择已准备版本、训练设备和参数。工程登记基准后，默认显示「基准增量训练」。也可分别提取上下文、训练声学或上下文模型。「完整流程从头训练」从新的分析版本开始。查看结果时区分选模指标、基准指标与验收状态。
5. **困难样本**。试听训练样本，标记实际发声区间并判断切分或续接位置。[双轴标注与短句实验](docs/phrase-review.zh-CN.md)介绍复核队列、可选的人工声学标签和三个随机种子的训练流程。短句实验不会安装模型。
6. **边界实验与候选排序**。先按人工声学标注核对发声起止，再检查工程字幕需要的编辑量。[边界实验与回放](docs/boundary-experiments.zh-CN.md)介绍计分审计、候选排序、三个种子的一致性检查和固定预测回放。
7. **声学起止实验**。固定已有排序器，用实际发声端点和连续发声片段训练起声与收声检测器。对照候选数量、整句命中和长音误切，按[声学起止训练说明](docs/boundary-experiments.zh-CN.md#7-声学起止训练)复算。
8. **成对换气实验**。固定声学起止实验，训练分类器判断收声与再起声之间的声音是否属于连唱或连续对白。按[换气训练说明](docs/boundary-experiments.zh-CN.md#8-成对换气训练)比较误切和漏切。
9. **断句修复实验**。使用 `repair-train` 和 `repair-evaluate` 分别验证误切接回、重新起声和句尾修正。详见[断句修复](docs/boundary-experiments.zh-CN.md#9-断句修复)。
10. **独立收声实验**。固定原句起点、数量和声部，比较实际发声结束位置和工程字幕终点。参见[独立收声](docs/boundary-experiments.zh-CN.md#10-独立收声)。
11. **双时间实验**。分别验证人声的收声点和字幕的显示终点，用 `dual-train`、`dual-evaluate` 检查截尾及直接替换字幕终点的代价。详见[双时间实验](docs/boundary-experiments.zh-CN.md#11-双时间实验)。
12. **句内断句**。用 `internal-train` 和 `internal-evaluate` 比较三轮训练在单声部发言内补出停顿的效果。详见[句内断句](docs/boundary-experiments.zh-CN.md#12-句内断句)。
13. **任务管理**。两个应用共用工作区写锁和任务记录。从另一终端执行 `jobs`、`logs <id> --lines 200` 可查询任务与日志，`cancel <id>` 可请求取消。导入在当前表单内显示日志和取消入口。等待本地任务结束或取消后再关闭客户端。常规模型包的验收与安装见第 5 节。

下面的命令示范逐步执行。请按实际样式修改[示例模板](docs/mapping.example.json)，检查预览，只有全片都校对过时才传 `--fully-checked`。命令行将结果 JSON 写入标准输出，运行日志写入标准错误。查看日志的命令直接输出文本。

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs workspace
pwsh ./tools.ps1 -Target Cli -ToolArgs profiles --ass data/incoming/song.ass
pwsh ./tools.ps1 -Target Cli -ToolArgs preview --ass data/incoming/song.ass --mapping-profile docs/mapping.example.json
pwsh ./tools.ps1 -Target Cli -ToolArgs import --media data/incoming/song.m4a --ass data/incoming/song.ass --title Song --mapping-profile docs/mapping.example.json --fully-checked
pwsh ./tools.ps1 -Target Cli -ToolArgs analyze --version trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs report trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs prepare --version trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs train --version trial-01 --device auto --epochs 80 --seeds 17,29,43
pwsh ./tools.ps1 -Target Cli -ToolArgs run-report trial-01
```

脚本的 `Build -Target All` 用于编译应用。CLI 子命令 `build --version <新版本>` 会实际执行完整训练。分步处理可用 `context --version trial-01` 和 `train-context --base-version trial-01 --version trial-01-context`。终端导入旧入口 `pwsh ./scripts/sample-import.ps1` 仍可用。使用 `Publish -RuntimeIdentifier win-x64` 或 `osx-arm64` 可发布依赖 .NET 10 Runtime 的 `AegiNext.Koumori.Tools.Cli`。从仓库外启动可执行文件时传 `--project <项目根目录>`。

### 本机模板与训练基准

「保存到本机」写入 `data/mappings/`，工程可共享的模板放在 `configs/mappings/`。两端递归读取 JSON。选择字幕后优先使用手动指定的模板，其次使用与 ASS 哈希匹配并通过校验的登记快照。新素材只有在具体样式覆盖过半、至少含一条主行、无规则冲突时才能自动选中。依次比较明确匹配行数、规则具体程度和匹配组合数。并列或证据过少时需手选。只有通配符命中时不会自动套用。已登记素材保持原有标注，更新时需显式选择修订。

`data/quarantine.json` 按完整媒体 SHA-256 隔离错版样本，登记和原件仍保留。可在 `data/training-sources.json` 指定必须加入训练集的媒体，划分时会纳入整个同源组。隔离变化或划分不符时需重新准备特征。两个文件和 `data/generation.json` 均为本机配置，格式见[基准与同源审计](docs/generation-refinement.zh-CN.md)。

训练前先执行 `check-baseline`。它核验已验收包、模型来源、旧语料哈希和新数据划分。检查通过后可分别提取上下文和启动增量训练。桌面版缺少上下文时，第一次点击「先提取上下文」只会准备上下文，完成后需另行点击「开始增量训练」。`train` 和 `build` 分别用于从头训练声学模型及执行从头训练的完整流程。

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs check-baseline --version trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs context --version trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs refine --version trial-01 --device auto --context-epochs 12
```

### 标注规则与试听分段

- 模板中 `style` 精确匹配，`*` 表示任意样式。`actor` 和 `effect` 省略或为 `null` 表示任意值，空字符串只匹配空字段。桌面编辑时用 `*` 表示任意值。精确字段更多的规则优先，同优先级标注不一致会列为冲突。
- `primary` 产生训练目标，`translation` 关联同角色同时段的主行，`ignore` 排除非人声行，`pending` 留待复核。人声类型为 `speech`、`singing` 或 `unknown`。模板优先于整片类型。登记时保存模板快照，后续编辑模板不会改变历史登记。未映射、冲突、待复核或不能配对的译文会遮蔽相关区间，防止将漏标语音用作静音。没有模板的旧流程保留原有类型声明和样式判断。
- 训练在准备阶段从原件和已登记的标注生成区间。若要试听，在素材库选中素材，点击「导出所选分段」。也可用 `pwsh ./tools.ps1 -Target Cli -ToolArgs export --version clips-01 --source-media <登记媒体路径或哈希>`。省略 `--source-media` 会导出全库。新目录中的 `singing`、`multi`、`ordinary` 分别保存演唱、多人联动和普通对白的 WAV 与 ASS。演唱优先，已标注的不同角色轮流发言也属于多人。重叠发言共享一段音频，保留各自的字幕行。`segments.json` 记录原始时间、采样位置和来源。导出文件无需再次导入。

### 整段已经校对

```powershell
pwsh ./scripts/koumori.ps1 AddSample `
  -Video 'data/incoming/片段.mp4' `
  -Ass 'data/incoming/片段.ass' `
  -Title '片段标题' `
  -Domain speech `
  -FullyChecked
```

未提供模板时，`-Domain speech` 表示讲话，演唱使用 `singing`。两者混合可填 `mixed`，不确定可省略，工具保留逐句样式推断；明确指定 `speech` 或 `singing` 会用于该录音的训练标签。

工具会生成下面的一一对应结构，原输入文件保留：

```text
data/source/nano/片段标题/
  nano_<媒体SHA256前12位>.mp4
  nano_<媒体SHA256前12位>.ass
```

同时更新 `data/source-manifest.json`，保留源 ASS、文件身份与覆盖范围。ASS 中的媒体引用会更新为新文件名，字幕事件和时间轴保持原样。重复导入同一内容会复用，不会多收一份媒体。

### 只有部分区间已经校对

把已校区间保存为 JSON，单位为秒。区间必须位于媒体实际时长内。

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

对同一个媒体提供新版 ASS，并加 `-ReplaceAss`；仍需明确已校覆盖。旧稿、旧覆盖和来源记录会归档。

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
2. 提取对齐媒体零点的 16 kHz 单声道音轨，执行同源指纹审计，再划分训练、校验、测试集。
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

1. 打开 **设置 → 语音分析**，启用 Koumori，手动选择含 `manifest.json` 的模型目录。
2. 时间线工具栏打开“模型吸附”，拖动起止点使用候选边缘。
3. 打开 **视图 → 语音分析 → 自动打轴**（第二个标签），分析当前媒体、复核候选，再添加字幕轴。

启用后，打开含音轨的项目会在后台准备分析结果，任务中心可查看进度。当前 `2026.10.25.14` 为八文件 schema 3 包：`model.onnx` 负责生成，`snap-model.onnx` 负责吸附，共用 Whisper 编码器；需使用支持 schema 3 的 AegiNext 构建。

## 人声识别

打开 **视图 → 语音分析 → 人声识别**（第一个标签）。桌面与 MCP 使用同一套推理流程。Koumori 提供候选时间轴，Nemotron 3 检测发言和重叠区间，CAM++ 匹配声纹并对陌生人聚类，SOND + SV 对重叠发言的候选人评分。复核时试听原混音。转写另需 Whisper。

### 安装运行模型

使用支持人声识别的 AegiNext 和模型 Release 附件 `AegiNext-Speech-Models-v1.0.0.zip`。解压到新目录，保留四组模型的目录结构。在 **设置 → 语音分析** 中启用 Koumori，手动选择完整的 `models/koumori` 目录。在 **管理模型…** 中导入其余文件。

| 模型分类 | `models/` 下的文件 |
| --- | --- |
| 说话人分段 | `nemotron3/nemotron3-diar-step-offline.onnx` |
| 声纹识别 | `campplus-zh-en/embedding.onnx` |
| 重叠发言识别 | 同时选择 `sond/sond.onnx` 和 `sond/sv.onnx` |

Nemotron 3 与 SOND + SV 安装到程序目录，需要写入权限。CAM++ 安装到当前用户的模型目录。即使音频没有重叠发言，分析前也会检查四组模型。Koumori 使用所选设备，其余三组在人声识别中使用 CPU。本次发布包附带可选的 [nano v2 声库](src/koumori/speech_models/nano-v2.zh-CN.md)，包含声纹特征，不含原始录音。

**预计总人数**包含未登记的说话人，可留空。填写后会用于二次聚类，同一人可以保留多个声纹中心。勾选**本场候选**可缩小声库比对范围，留空则使用整个声库。未匹配的人声仍可匿名分组。

MCP 的 `run_speaker_analysis` 可传入 `expectedSpeakerCount` 和 `rosterRoleIds`。使用 `list_speaker_profiles` 查询声库角色 UUID。可用 `timingResultId` 复用覆盖选区的有效结果。返回的 `timingMode` 为 `koumori_joint`，`get_speaker_evidence` 提供 `overlapEvidence`。旧客户端请移除 `targetRoleIds` 和 `extractOverlaps: true`。只查看某个角色时，用 `speakerId` 筛选 `get_speaker_result`。

### 打包与校验

完成环境准备后，从仓库根目录执行命令。输入可以是已校验并解压的模型包中的 `models` 目录。每组保留[发布清单](src/koumori/speech_models/manifest.json)中的许可和说明。更新版本时，按主程序仓库的 `src/AegiNext.Speech/Models/SpeakerModelCatalog.cs` 核对 ONNX 文件名、字节数和 SHA-256，同步更新发布版本号及安装说明。原有 `Accept` 和 `Install` 仍只管理 Koumori 打轴模型。

复现含声库的发行包时，请把已导出的 `nano-v2.aegivoice` 放在 `artifacts/speech-input/voices/`。省略 `--voice` 可构建不含声库的基础包。打包命令只接受清单指定的声纹文件，不会扫描本机声库。

```powershell
pwsh ./scripts/run.ps1 koumori speech build --models artifacts/speech-input/models --voice artifacts/speech-input/voices/nano-v2.aegivoice --output artifacts/speech-releases/speaker-v1.0.0/upload
pwsh ./scripts/run.ps1 koumori speech verify artifacts/speech-releases/speaker-v1.0.0/upload/AegiNext-Speech-Models-v1.0.0.zip
```

输出目录必须尚不存在。命令先按固定清单核对包内文件，再生成本地发布目录。公开附件只有 ZIP 和 `SHA256SUMS.txt`。验证下载文件时可添加 `--sha256` 并传入发布页上的 ZIP 摘要。命令不会自动上传文件或修改已安装模型。

## 目录速查

| 路径 | 内容 |
| --- | --- |
| `configs/corpus.json` | 源路径、来源分组与划分参数 |
| `data/source/nano/` | 已登记、同名配对的媒体和 ASS |
| `data/source-manifest.json` | 配对、哈希、来源与已校/未知范围 |
| `data/source-provenance/` | 导入原稿和修订的可追溯副本 |
| `data/annotations/<media_sha256>/` | 人工声学标签与训练样本复核决定 |
| `artifacts/experiments/<版本>-phrases/` | 困难样本队列与短句实验报告 |
| `artifacts/experiments/<版本>-boundaries/` | 边界实验报告、固定预测与可选回放结果 |
| `artifacts/experiments/<版本>-ranking/` | 候选排序报告、三个种子的开发集预测与历史回归结果 |
| `artifacts/experiments/<版本>-vocal/` | 声学起止实验、所用排序实验编号、冻结预测和漏句诊断 |
| `artifacts/experiments/<版本>-pairs/` | 换气实验、声学起止实验编号、按来源校准的门槛及候选分数 |
| `.agents/skills/aeginext-koumori-import/` | 随项目自动发现的样本导入 Skill |
| `tools/AegiNext.Koumori.Tools.sln` | 训练管理工具、共享核心和测试 |
| `artifacts/workflow/jobs/` | 工作区任务记录和日志 |
| `artifacts/segments/<版本>/` | 分组试听片段和原时间索引 |
| `artifacts/sample-import/logs/` | 桌面和终端的导入日志 |
| `artifacts/tools/sample-import/` | Windows x64 / macOS arm64 终端发布产物 |
| `artifacts/analyses/<版本>/` | 快速数据分析报告 |
| `artifacts/corpora/<版本>/` | 完整数据审计、划分清单和对齐 PCM |
| `artifacts/prepared/<版本>/` | 声学特征和训练集归一化参数 |
| `artifacts/context/<版本>/` | 固定编码器和 train/validation 上下文缓存 |
| `artifacts/runs/<版本>/` | 配置、断点、校验报告和候选模型 |
| `artifacts/model/` | 当前安装的模型 |
| `artifacts/model.previous/` | 上一模型 |
| `artifacts/models/<版本>/` | 已归档的不可变模型版本 |

## Apple Neural Engine 编码器候选

在安装了 Xcode 和固定 Whisper 编码器依赖的 macOS 上，可以用经过验证的 Whisper-small 检查点直接导出紧凑的 Core ML 程序。模型保持 Float32 的 `mel` `[1,80,3000]` 输入和 `hidden` `[1,1500,768]` 输出，内部采用 FP16 计算，并可指定保留 FP32 的算子。单独安装导出所需的 Core ML 依赖即可。

```sh
uv pip install --target .cache/coreml-export --python .venv/bin/python coremltools==9.0
.venv/bin/python -c 'import sys; sys.path.append(".cache/coreml-export"); from koumori.ml.coreml_native_export import main; main()' \
  --package artifacts/model --checkpoint .cache/whisper/small.pt \
  --output artifacts/models/mobile-acceleration-2026.10.25.14/coreml-native --preserve-op layer_norm
```

导出程序会验证基础图和检查点、编译适用于 iOS 26.0 的模型，并在 `variant.json` 中记录 `encoder.mlmodelc` 的逐文件校验值。候选目录的 `validationStatus` 为 `candidate`，通过数值和完整音频质量对照以及实际设备的性能验证后才可用于正式发布。

在同一导出环境中运行完整录音的 CPU 基准对照。可以多次指定 `--audio` 添加录音，并指定 `--recordings-index` 和 `--segments-index` 比较人工校对的边界。`--profile` 会记录当前 Mac 的 Core ML 计算计划中首选的计算设备和估计开销。

```sh
.venv/bin/python -c 'import sys; sys.path.append(".cache/coreml-export"); from koumori.ml.acceleration_validation import main; main()' \
  --package artifacts/model --variant artifacts/models/mobile-acceleration-2026.10.25.14/coreml-native \
  --audio /path/to/audio.wav --provider coreml-native --cache .cache/coreml-validation --profile \
  --report artifacts/models/mobile-acceleration-2026.10.25.14/coreml-native-regression.json
```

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
