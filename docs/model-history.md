# 模型与训练历史记录

本页保存从 README 迁出的历史数据、实验与验证记录，描述各阶段当时的状态。当前版本和日常操作以 [README](../README.zh-CN.md) 为准。


利用人工校对过的 ASS 与对应音频，学习字幕制作中的断句、起止、留白和重叠。监督目标始终是原样本的制作时间轴；不把它改写成纯语音活动区间，不生成字幕文本。

## 目录与数据边界

本仓库负责语料、训练和模型导出。桌面集成位于相邻的 AegiNext 产品仓库 `/Volumes/Data/Home/OpenSource/aegi-next`。

| 路径 | 内容 |
| --- | --- |
| `configs/corpus.json` | 源目录、整理清单、划分种子、配对和分组参数 |
| `data/source/nano/` | 标题目录下的同名短 ID 视频与已校 ASS，只读输入 |
| `data/source-manifest.json` | 明确配对、文件校验值、已校/未校区间和原稿来源 |
| `data/inventory/` | 原始文件调查与可追溯信息 |
| `data/selected/` | 选中 ASS 原件的副本与来源 |
| `data/manifests/` | 录音、gold 区间、源组及划分清单 |
| `data/processed/` | 对齐媒体时间原点的 16 kHz 单声道 float32 PCM |
| `artifacts/model/` | 桌面程序固定加载目录，完整训练与导出成功后替换 |
| `artifacts/models/<version>/` | 按版本保留、不可改写的模型包（schema 1 四文件，schema 2 七文件，schema 3 八文件） |
| `artifacts/corpora/<version>/` | 本版本独立的清单、选稿、PCM 与数据审计 |
| `artifacts/prepared/<version>/` | 本版本声学特征、仅用训练集计算的归一化参数 |
| `artifacts/runs/<version>/` | 参数、断点、验证/测试报告、冻结记录和导出原件 |
| `artifacts/runs/prepared-f32/` | 旧命令的默认特征缓存，历史模型不依赖其当前内容 |
| `artifacts/reports/` | 数据调查、排除项、指纹归组报告 |
| `artifacts/tests/` | 跨语言、桌面、发布测试记录 |
| `.cache/`、`.tools/`、`.venv/` | 本项目自己的缓存、Python 和依赖 |

原始 `/Volumes/Data/Home/aegi/Samples/切片/` 只读。真实语料、派生音频、训练特征、训练权重和临时产物均由 Git 忽略；`tests/ml/fixtures/contract-v1/` 中的小型合成契约数据随测试源码维护。

默认数据源已改为项目内整理后的归档。`configs/corpus.json` 中的 `source_root: "../data/source"`、`source_manifest: "../data/source-manifest.json"` 和 `source_provenance_root: ".."` 都相对**配置文件所在目录**解析，不受启动目录或 `--workspace` 输出目录影响；绝对路径仍可使用。清单中的视频/ASS 路径相对 `source_root`，合并报告路径相对 `source_provenance_root`。迁移项目时一并复制源目录、清单及其引用的合并报告即可，历史“切片”路径仅用于溯源，无须保持可访问。清单模式校验文件哈希、明确配对和已校范围，未校区间不参与监督；添加或替换样本时须同步更新清单中的配对、哈希与覆盖，避免悄悄漏读文件。省略 `source_manifest` 则使用旧的“已校”文件名筛选方式。

文件按 `nano_<视频 SHA-256 前 12 位>.mp4` 与同名 `.ass` 成对保存，标题目录和清单中的 `display_title` 保留可读名称。例如 `data/source/nano/【全熟】22w纪念回/nano_d0fc3f47e1ab.mp4` 对应 `nano_d0fc3f47e1ab.ass`。prepare 自动扫描同目录同名配对，再用完整视频 SHA-256 和 ASS SHA-256 核对已校身份；不再依赖清单中记录的物理位置。只移动目录或成对改名不会改变 recording ID、已校范围和逻辑来源分组。孤立文件、同名多视频、重复视频或未经登记的内容会明确报错；新增样本和 ASS 修订仍须登记已校范围。ASS 内部的 Audio File、Video File 已同步到当前视频名。

## 环境与执行

需要 `uv`、`ffmpeg`、`ffprobe`。`scripts/run.sh` 将 Python 3.12、包缓存、Torch 缓存和临时目录固定在本仓库；首次执行会安装锁定依赖。训练优先使用 Apple Silicon 的 MPS，推理使用 ONNX Runtime CPU。

完整重训使用一个入口，**模型版本由训练脚本的 `--version` 参数指定**：

```sh
./scripts/train.sh --version 2026.10.23.1
# 需要调整训练设置时，同时指定新版本。
./scripts/train.sh --version 2026.10.23.2 \
  --seeds 17,29,43 --epochs 80 --patience 10 --batch-size 8 --device mps
```

脚本顺序执行完整数据/指纹检查、特征准备、真实四窗100步过拟合检查、三种子训练、验证标定、冻结评估和ONNX导出，然后校验四文件哈希，保留版本包并替换 `artifacts/model/`。桌面模型目录固定指向此目录即可，之后无需跟随每次run目录修改。旧固定包保留在 `artifacts/model.previous/`；安装异常会回滚。`models/<version>` 已有不同内容时拒绝覆盖，同内容重复执行保持原包。

版本同时记录于 `configuration.json`、`last.pt`、`evaluation-freeze.json`、`manifest.json` 的 `modelVersion` 和 `modelId`。相同参数/输入的中断可用原命令恢复；版本内的配置、来源清单、前端或ML源码发生变化则拒绝续跑，需选择新版本。断点包含独立复制的最佳权重，恢复时可重建因中断而缺失或损坏的 `best.pt`。运行状态位于 `artifacts/runs/<version>/pipeline.json`，并发启动同一版本会被拒绝。

流水线检查 `source-manifest.json` 中的历史划分和 `artifacts/models/` 既有版本的媒体/来源组曝光；当前版本的来源信息冻结在 `source-history.json`。已用于历史训练、验证或测试的来源不能因改名、重划分或重新裁切变成独立验收。此时仍可完成本地回归模型，但 `independentTestVerified=false`、质量判定保留 `not_met`；写入 `artifacts/model/` 不代表获得正式发布资格。

以下分阶段命令保留用于诊断和明确控制评估时机：

```sh
./scripts/run.sh koumori data --config configs/corpus.json
./scripts/run.sh koumori ml fixture --output artifacts/contract-fixture
./scripts/run.sh koumori ml prepare \
  --recordings data/manifests/recordings.jsonl \
  --segments data/manifests/segments.jsonl \
  --output artifacts/runs/prepared-f32
./scripts/run.sh koumori ml overfit \
  --prepared artifacts/runs/prepared-f32 --output artifacts/runs/overfit-f32 --device mps
./scripts/run.sh koumori ml train \
  --prepared artifacts/runs/prepared-f32 --output artifacts/runs/new-run \
  --version diagnostic-1 \
  --seeds 17,29,43 --epochs 80 --patience 10 --batch-size 8 --device mps
# 仅导出验证集候选供本地试用，不访问测试集，不获得正式发布资格。
./scripts/run.sh koumori ml export-candidate \
  --prepared artifacts/runs/prepared-f32 --run artifacts/runs/new-run --device mps
# 训练结束后先检查 validation.json；确定方案后才执行独立测试和导出。
./scripts/run.sh koumori ml finalize \
  --prepared artifacts/runs/prepared-f32 --run artifacts/runs/new-run --device mps \
  --version diagnostic-1 --historical-test
./scripts/run.sh pytest
```

`data --skip-fingerprints` 仅用于临时配对检查，不能把它当成已完成防泄漏的正式数据划分。正式训练须等指纹审计完成并冻结清单。训练通过 `last.pt` 续跑；不为缩短运行时间而静默缩小每轮样本数。`train` 只访问训练/验证数据，`finalize` 才冻结方案并访问测试数据。已经含 `evaluation-freeze.json` 的输出目录不能再次用于训练；新实验使用新目录。手动 `finalize` 对已见来源须带 `--historical-test`，完整流水线自动判定并记录。

训练默认保留验证表现更好的 `pit-weighted-edges-v1` 损失。可用 `--loss-objective pit-balanced-edge-classes-v2` 复现分别归一化正负边缘类的实验；coverage、unknown mask、原始 ASS 边缘和匿名槽 PIT 保持一致。该实验本轮三种子均未优于已有微孔修正，因此不作为默认训练或本机替换模型。断点记录损失版本，不允许跨损失版本静默续训。

新包的默认解码采用 100 ms 最短候选、最多 50 ms 的微孔桥接以及成对内部边缘；常规验证标定比较 100/150 ms 最短候选和 0/30/50 ms 微孔上限。真实成对停顿与跨槽重叠保留，媒体和分析范围裁剪后再次检查最终时长。旧包的显式参数仍按原配置解释，因此仅更新桌面程序不会替换旧包中的 10 ms 门槛。

吸附标定同时检查 95% 精度与 60% 覆盖率，default profile 还必须通过对白/演唱各自检查。无可行门槛时保存 `insufficient_quality` 和完整阈值诊断，实验包不获正式发布资格。报告中的 `unique_reference_edges`、来源组数区别于同一边缘的多个扰动探针。`snap_ui_zoom` 的 20/100/400 DIP/s 报告仍使用固定 ±50/100/150/250 ms 初始误差，表示真实像素限距下的捕获率；高缩放下部分探针在吸附半径以外，不能直接把这些比例当作 60% 模型覆盖率门槛。

## 离线上下文融合训练

针对句内假边缘与长句碎裂，新增独立的 schema 2 路径：固定多语言 Whisper-small 音频编码器，保留原有 10 ms 声学分支，再训练零初始化的上下文纠错分支。初始化与父包逐值相同，原声学分支默认冻结。训练缓存与 C# 部署使用相同的 CPU ORT FP32 encoder 和全局固定 30 秒分块，未知覆盖和匿名重叠槽继续保留。

编码器依赖使用可选 extra，先导出与核验，再提取 train/validation 上下文，最后使用 `koumori ml train-context` 训练。完整命令、固定模型来源、七文件包契约、数值证据及运行状态见 [离线上下文模型 v2](contextual-model-v2.md)。代码和合成/真实数值对照通过，或已暴露反馈能过拟合成功，都不等于制作质量已通过；实际候选必须同时通过验证集与反馈回归门槛，未通过时保留父包。

后续训练支持 `--initial-context-package` 恢复完整上下文父模型，配合 `--calibrate-snap` 在每轮联合标定，及 `--guard-actual-quality` 检查实际吸附、准确句召回和逐录音退化。可选稀疏边缘损失 `pit-sparse-boundary-regularization-v8` 同时约束句内、句外及空槽假峰，旧目标和默认损失保持兼容。固定实验矩阵、热启动命令、全面升级门槛与执行结果见 [2026-10-25 自动训练与模型筛选](training-optimization-20261025.md)。

终点专用训练进一步固定父模型，只学习 195 个终点投影参数。schema 3 将自动生成与吸附分开，共享一次音频编码器计算；生成图保留父包，吸附图使用学习到的终点改进。缓存、能力检查、训练、八文件导出与原生复验命令见 [保留自动生成结果的终点吸附训练](generation-snap-training.md)。

## 当前语料

| 划分 | 独立来源组 | 音频 | 金标句 | 讲话 / 演唱 | 已知覆盖秒数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 53 | 54 | 11,220 | 9,547 / 1,673 | 49,507.595 |
| validation | 7 | 7 | 1,561 | 1,197 / 364 | 6,019.487 |
| test | 9 | 9 | 1,226 | 1,188 / 38 | 6,014.898 |

2026-10-23 根据当前目录重建为 70 对视频/ASS、69 个来源组、14,007 个金标区间，对应 88 份已校原稿，其中 22 份分段合并为 4 份 ASS。62 对覆盖完整、8 对保留明确的未校区间；281 对真实重叠、最大并发 3。4 个未知尾段的原末句在 `data/inventory/excluded_events.jsonl` 中记录，未裁句或扩大已校范围。已删除的 12 对不再进入当前清单，旧 selected、音频、指纹、特征及验证副本中的过期派生物已清理。

当前 `data/manifests/`、`data/selected/` 和 `artifacts/runs/prepared-f32/` 已同步到这 70 对。版本 `2026.10.23.1` 已用当前语料重新完成指纹审计、70份PCM校验、归一化计算和完整重训；本版独立数据位于 `artifacts/corpora/2026.10.23.1/`，特征位于 `artifacts/prepared/2026.10.23.1/`，不依赖可变的旧默认缓存。`training-v1` 等旧模型与历史报告继续保留。

音频以容器媒体零点为时间原点，保留音轨起点前与容器结束前的静音，精确帧数为 `round(duration * 16000)`。使用 `pcm_f32le` 并保留大于 1 的混音振幅；旧的 S16 特征缓存不参与正式训练。

运行时为模型使用独立的顺序音频解码器，将已解码前缀缓存在当前工作区的 scratch 目录。16 kHz float32 每小时约占 220 MiB，内存按块使用；重复分析和向前回看复用缓存，取消单次任务保留已完成前缀，切换媒体或关闭工作区后释放。首次分析靠后的时间段需要先解码其前缀，因此首用延迟包含媒体解码，不能用纯 ONNX 耗时估算。训练采用的 FFmpeg `async=1` 时间戳补偿只由模型显式请求，普通播放继续保留原媒体的小间隙。

## 数据与训练方法

- 以已校 ASS 为监督来源，恢复特效/卡拉 OK 的原句；保留行号、文件身份与恢复依据。双语副本用于溯源，不通过平均边缘制造新标签。
- 从录音源组进行约 80/10/10 的训练、验证、冻结测试划分。相同源录音的不同切片不能跨集合；共享片头、伴奏需区别于同一段实际录音。
- 未校覆盖区使用 unknown mask；视频中无法观测的字幕尾部和无法确认的版本配对会记录为问题，不猜测偏移。
- 输入为 80 维 log-mel 能量、log-RMS 和谱变化率，25 ms 分析窗、10 ms 帧步长。每次输入 2048 帧，中央 1024 帧为输出，左右各保留 512 帧上下文。
- 小型膨胀卷积 TCN 同时预测多个匿名槽的区间覆盖、起点与终点，以 PIT 处理槽交换。相接但没有静音的句子仍有独立边缘；真实重叠保留。
- 三个随机种子训练，验证集用于早停、选种子和解码/吸附阈值标定，冻结测试集只用于最终报告。

目标是制作辅助级：接受的吸附至少 95% 距已校同类边缘不超过 50 ms、符合条件的覆盖率至少 60%；自动生成至少 80% 的候选与 gold 起止一致到 50 ms 内。对白和歌唱分别评估，漏句、多句、恶化率另报。自动免修改率的机器结果是 gold 一致率代理，真实制作观感仍需人工验收。离线吸附覆盖率采用 250 ms 搜索范围；桌面另有 8 DIP 限距，实际覆盖率随缩放变化。

## 当前本机实验版本 2026.10.25.13：保留生成结果，改进终点吸附

当前 `artifacts/model/` 已安装 `koumori-generation-snap-2026.10.25.13`，不可变历史副本在 `artifacts/models/2026.10.25.13/`，原 `.25.1` 完整保留在 `artifacts/model.previous/`。新包为 schema 3，共八个文件、约 357 MB。`model.onnx` 负责自动生成，`snap-model.onnx` 负责吸附；两张图共用一次 Whisper 编码器计算。

生成图、分句参数和全部生成概率保持 `.25.1`，在同一七条 validation 上，F1@50ms 仍为 24.3049%，Mean IoU 仍为 0.756227。终点 raw 匹配由 849 增至 875，recall 由 55.1299% 升至 56.8182%；实际终点吸附精度由 62.0178% 升至 62.7410%，覆盖由 71.8750% 升至 72.7324%，恶化率由 13.5786% 降至 13.2312%。对白和演唱的分项也通过全部非退化门。收益有限，正式质量仍为 `not_met`。

真实部署包已重算全部七条 validation 与两条审核训练录音，并完成真实 PCM、共享 encoder、两张 head、整段/子范围/跨核心/媒体尾部的 Python/C# 对照。最终 ML 测试 842 项、C# 核心测试 203 项、Desktop 集成测试 9 项均通过且没有跳过；两个目标平台的模型包装测试 31 项通过。本机 Release 和 Debug 构建均已更新，Debug 构建为 0 警告、0 错误；Windows 实机和物理 GUI 验收仍未执行。

AegiNext 继续使用原设置、时间线“模型吸附”开关和菜单中的自动打轴窗口。正在运行的旧程序需要重启到本次构建才能加载 schema 3；原本指向本项目 `artifacts/model/` 的设置路径可继续使用。训练、缓存、复现命令和完整证据见 [保留自动生成结果的终点吸附训练](generation-snap-training.md)。

## 历史本机实验版本 2026.10.25.1：离线上下文与整句连续性

该版曾作为上一阶段的本机稳定实验模型，历史副本位于 `artifacts/models/2026.10.25.1/`；它现为 `.25.13` 的生成父模型及 `artifacts/model.previous/` 回滚包。更早的 `2026.10.24.1` 仍保留在 `artifacts/models/2026.10.24.1/`。该七文件包约 355 MB，需要支持 schema 2 的桌面构建。

模型保留冻结的父声学分支，增加固定Whisper-small音频编码器及学习到的上下文纠错分支。61条train/validation的6962个FP32 context（约19.716小时）已通过哈希、数值、顺序和幂等检查；test没有参与训练或校准。原固定snap阈值实验 `.24.8` 仍记录为 `parent_retained`；新独立版本对其全部12个checkpoint正规联合校准，选择epoch5，导出后以CPU ORT重算全部validation与审核反馈通过。

同一7条validation的按录音平均F1@50ms由18.9198%升至24.3049%，Mean IoU由0.744249升至0.756227；全部raw起点峰P/R/F1由51.6722%/71.6525%/60.0438%升至59.6688%/72.9589%/65.6480%，终点由33.0604%/55.0649%/41.3155%升至34.5825%/55.1299%/42.5031%。Speech/singing的F1和IoU均改善。终点recall仅多一个匹配，进步较小，整体模型仍未达到正式制作质量目标。

截图中的23.72–31.02秒长句现为一整段、下一句保留，句内假粘滞起止均为零；此前170.18–175.98秒长句与相邻反例也通过回归。它们是已暴露train反馈，不能作为独立泛化证明。ML320、C#core114、逐core真实概率1、Desktop真实包集成9、打包10项均通过，零跳过；项目打开整段后台任务完成、进度1且不改文档。`qualityAcceptance`继续为`not_met`，不进入正式release；Windows实机与人工GUI制作验收未执行。

详细方案、严格八门/域门、数值验收、回放图与本地安装证据见 [离线上下文模型 v2](contextual-model-v2.md)。

## 上一版本 2026.10.24.1：句内停顿

固定模型目录仍为 `artifacts/model/`，新副本位于 `artifacts/models/2026.10.24.1/`。本版复用2026.10.23.1的ONNX声学权重和前端，只更新解码器，使用独立的 `coverage-boundary-slots-v2` 合约；应用需要包含v2解码器的新构建。旧v1包继续按旧语义读取，旧运行库不会静默忽略v2规则。

旧规则只桥接50ms微孔。coverage在一句字幕内部中断570ms时，会直接变成多个候选；存在较弱start/end峰时，即使连接coverage也可能再次切开。v2将微孔、句内短停顿和短残片恢复分开：同槽从可靠终点向前续接，要求外部起止锚点，可信内部end→start对保留分句，总跨度不超过本轮训练最长gold的21.01秒；记录已连接缺口，抑制其邻域的弱内部二次切分。候选置信度继续计算原始coverage均值，snap峰与门槛保留原样。

常规续句上限200ms，内部边缘门槛0.55。更长的600ms分支仅用于已接上短尾段、原始恢复残片不超过300ms、右端有可信start而左端无可信end的情形。直接放宽600–800ms会大量误合真句，已否决；简单logistic评分器也因验证效果不足被否决。53个其他train来源和7个validation没有触发最终长分支，不能据此声称长停顿的普遍质量已通过验收。

用户反馈的“这么一想确实日本人不怎么向不认识的人搭话”金标为170.18–175.98秒；本版将170.13–172.87、173.36–173.59、173.70–175.91三段恢复为170.13–175.91一段。起止仍有50/70ms偏差，需要制作复核。该例是明确的反馈回归，当前属train、历史属test，没有伪装成独立验证。

当前同一7条validation：候选1,942→1,889，起止均在50ms内的一致候选404→413，一致率20.803%→21.863%，总体F1 23.066%→23.942%，>=3秒长句的碎片指标191→173。代价为新增5对明确真句误合，IoU未匹配参考比例15.439%→16.336%；新包仍为 `not_met`，不能作为质量已通过的正式发布。常规训练标定也已纳入关闭/200ms续句候选，跨度仅从train标签计算；稀有长残片分支不自动用零触发validation标定。

本机此前指向已清理的 `runs/2026.10.23.1/package`，现仅将 `Koumori.ModelDirectory` 修复为稳定目录，其他偏好保留，原文件备份在 `artifacts/local-backups/preferences-before-sentence-pause-repair-v1.json`。新包生效需要重启含v2运行库的AegiNext构建。实验与负例审计位于 `artifacts/runs/sentence-pause-repair-v1/`，实际版本记录位于 `artifacts/runs/2026.10.24.1/`。

## 上一版本 2026.10.23.1

`./scripts/train.sh --version 2026.10.23.1` 已完成整条流水线。三种子17/29/43分别20/20/14轮早停，验证宏域F1@50ms分别19.219%/17.280%/15.581%，选择seed17。固定模型目录为 `artifacts/model/`，不可变版本副本为 `artifacts/models/2026.10.23.1/`，完整运行和冻结报告在 `artifacts/runs/2026.10.23.1/`；模型ID为 `koumori-tcn-2026.10.23.1-f475fc67-s17`。

本版保留150ms最短候选、50ms微孔桥接、成对内部边缘；起点/终点吸附标定阈值为0.5/0.4，标定明确为 `insufficient_quality`。新旧包在**当前同一7条validation**、各自原始前端和default配置下的实际ONNX对照如下，不与旧10条验证录音的结果横比：

| 当前验证集指标 | 旧本机修复包 | 新版本 |
| --- | ---: | ---: |
| 宏域F1@50ms | 17.145% | 19.219% |
| 候选金标一致率 / 一致召回 | 18.759% / 24.023% | 20.803% / 25.881% |
| 总候选数 | 1,999 | 1,942 |
| 不足200ms / 不足500ms | 62 / 256 | 104 / 292 |
| IoU未匹配参考句比例 | 14.926% | 15.439% |
| 起点吸附精度 / 覆盖 | 92.72% / 12.65% | 84.39% / 72.19% |
| 终点吸附精度 / 覆盖 | 100% / 0.056% | 64.64% / 69.35% |

旧终点100%精度仅来自7次接受、1个独立参考边缘，不能视为有效覆盖。该轮新包的一致性小幅提高，但短候选更多，吸附精度明显降低；当次作为实验产物交付，**当时保留旧修复包，未自动激活新模型**。同条件对照见 `artifacts/tests/2026.10.23.1/validation-comparison.json`；后续用户实际选择与当前版本见上节。

新test的9个来源都已在历史模型中暴露：5个曾用于训练、2个验证、2个测试。因此本次冻结评估是历史来源回归，`independentTestVerified=false`；数值目标本身也未通过，最终 `quality-acceptance.json` 为 `not_met`，两个正式发布目标均拒绝该包。数据来源审计见 `artifacts/tests/2026.10.23.1/dataset-history.json`，其SHA与源清单SHA绑定在本版冻结记录中。工程链路通过不表示字幕制作或吸附质量已达标。

## 历史训练与修复结果

`artifacts/runs/training-v1/` 已完成三个种子的正式训练（17/29/43 分别 21/21/20 轮后早停），验证集选择 seed 43。模型包在 `artifacts/runs/training-v1/package/`。这是实际训练并导出的模型，但 `quality-acceptance.json` 判定 **not_met**，当前只能作为实验模型。

| 冻结测试指标 | 讲话 | 演唱 | 目标 |
| --- | ---: | ---: | ---: |
| 自动生成候选金标一致率（起止均 ≤50 ms） | 7.54% | 10.35% | ≥80% |
| 起点吸附精度 / 覆盖 | 94.62% / 13.84% | 91.86% / 4.76% | ≥95% / ≥60% |
| 终点吸附精度 / 覆盖 | 无接受候选 / 0% | 100%（仅14次） / 0.77% | ≥95% / ≥60% |

本轮旧版流水线在训练完成后自动运行了冻结测试；后续发现的成对边缘解码实验只作验证集消融，不替换这份独立测试报告。现有命令已拆成 `train` / `finalize` 两阶段，防止训练结束时意外触发最终测试。

后续有证据约束的微孔/短区间修正保存在 `artifacts/runs/microcoverage-validation-v1/package/`，仅完成验证集实验：总体候选一致率 10.09%→24.08%，金标一致召回 31.36%→31.61%，IoU 漏句率 4.63%→8.34%。分域一致率为讲话 28.40%、演唱 14.66%，同样标记 `not_met`，不能把这些验证结果当作独立测试达标。

本次碎片/吸附修复包为 `artifacts/runs/subtitle-timing-repair-v2/package/`：保留验证更好的旧 seed43 权重，使用 150 ms 最短候选、50 ms 微孔桥接及成对内部边缘，并修复无效切点丢区间和裁剪后残段。与本机此前使用的原始 `training-v1` 包在同一验证集、同一 default profile 下比较：候选 5431→2068，不足100ms候选2737→0，不足500ms候选3433→224；起止均在50ms内的一致率9.13%→25.15%，一致召回30.21%→31.67%。IoU漏句率2.98%→8.40%，说明减少碎片伴随漏检代价，仍须人工复核。

已完整尝试三种子平衡边缘损失实验 `artifacts/runs/subtitle-timing-v2/`，17/29/43分别21/15/16轮早停。该实验最佳宏域F1为18.68%，低于上述修复包26.19%，且终点吸附精度仍不足，未用于替换。原有严格吸附门槛保留；当前模型仍无法兼顾95%精度和60%覆盖，终点在很多区域没有可靠候选。缓存修复与明确的空状态解决了交互失效和误导，但不代表终点模型质量已达标。两个新包继续标记 `not_met`，不进入正式发布。

## AegiNext 使用与发布

支持 Windows x64 与 macOS 14 及以上的 Apple Silicon，不包含 Intel Mac。当前 ONNX Runtime 1.31.0 的 macOS 原生库要求 macOS 14。

1. 在设置的“自动打轴”页启用模型，可指定本地模型包目录；留空使用应用内 `models/koumori`。
2. 时间线工具栏开启“模型吸附”。候选由后台计算，拖动时固定快照；起点只吸起点，终点只吸终点，同距离优先普通吸附。Alt 临时关闭；经典打轴的 Shift 可临时反转各吸附开关。
3. 从“字幕 → 自动打轴…”分析当前媒体，在窗口中勾选、修改秒数并试听，添加到新轨道。重叠区间自动分轨，整批操作一次撤销。

Schema 1 模型包包含 `model.onnx`、`frontend.json`、`decoder.json`、`manifest.json`；schema 2 另含 `encoder.onnx`、`encoder-frontend.json`、`WHISPER-LICENSE.txt`；schema 3 再增加专门用于吸附的 `snap-model.onnx`，与生成图共享编码器。各文件以 SHA-256 校验，schema 2/3 都需要相应的新桌面构建。实验模型会明确标示；缺失、损坏或契约不符不会作为空成功结果返回。正式发布参数 `-KoumoriModelDirectory` 只接受通过质量门槛的已训练模型，拒绝合成 fixture 和未达标模型。

桌面吸附缓存复用已完成和正在计算的覆盖范围，按 1024 帧块对齐并预取上下文；视口小幅平移、缩放和窗口宽度变化不会反复清空候选。扩大范围期间保留同一媒体/模型的旧候选；上下文变化立即取消旧任务并清空。工具提示区分分析中、没有候选、仅起点/仅终点可用和失败。首次分析未完成时开始的拖动仍固定空快照，新候选作用于下一次手势。

执行证据与实际完成情况见 `docs/execution.md` 和 `artifacts/` 中的报告。合成契约测试通过不代表真实样本质量达标。
