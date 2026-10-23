# Koumori 执行记录

本轮已完成真实数据整理、三种子训练、ONNX 导出和 AegiNext 功能集成。**首版模型未达到制作辅助级质量目标，不能作为通过验收的正式模型发布。** 数据与工程验证通过不等于预测质量达标。

2026-10-23 目录与文件名整理后，当前输入已更新为 `data/source/nano/` 下的 70 对同名视频/ASS、69 个来源组、14,007 个金标区间。读取器按同目录同名自动配对，以完整内容哈希识别已校样本；标题目录保留，文件名统一为 `nano_<视频 SHA-256 前 12 位>`。当前清单、PCM 索引和 `artifacts/runs/prepared-f32/` 已重建，已删除及未纳入当前语料的派生缓存已清理；验证记录位于 `artifacts/source-layout-nano/`。随后已完成下述版本化重训。历史首轮部分的87段音频、15,195句及旧模型指标继续按原记录保留。

## 2026.10.24.1 句内停顿修复

用户截图已由当前ONNX在真实媒体中复现：`rec_ec1481562ed964e2` / `nano/被搭讪了/nano_627bf1fe3c20.ass:94`，gold170.18–175.98秒，原输出170.13–172.87、173.36–173.59、173.70–175.91。主槽slot2的coverage在172.77–173.34断570ms、173.59–173.69断100ms；前一孔有end0.517/start0.699弱成对峰，后一孔没有end>=0.5且并非静音。原50ms微孔桥接和150ms最短候选都无法恢复整句。

当前7validation的50–700ms残孔含128个同句孔、227个真实句间边界；仅扩大gap不可靠。16格有界规则比较否决600ms以上的常规连接：gap600ms/internal.65虽然长碎片191→160，却误合106对真句，F1下降。单次train-only logistic探针（排除用户源组）在validation precision仅35.9%，也未用于生产。

采用 `coverage-boundary-slots-v2`：同槽先执行旧microgap规则，再从右向左形成有外部终点锚的suffix；需要外start/end峰、两侧最短支持和21.01s跨度上限，有可信内部end→start对则保留分句。已连接gap的refinement邻域仅抑制弱内部再次切分，其他区域、snap峰、snap阈值、coverage置信度均保持原语义。配置新增可选gap/span/internal-threshold/fragment字段，缺省禁用；v1包启用新字段、非法参数及旧运行库加载v2都明确拒绝。

当前default为short200ms、internal start/end0.55。long最多600ms只在suffix已经接过短gap、原始首run<=300ms、右侧有可信恢复start而左侧无可信end时开放。初版只看fragment拓扑会错误连接“好悲伤…”和“真的是…毕业到底是什么呢”，已被可靠恢复start条件挡住；800ms更宽分支未采用。最终long门在排除用户整组后的53train及7val均0次实际连接，所有输出与short-only相同；这只说明此次回归未扰动，不能作为普遍有效性的证明。用户反馈单独回归恢复为170.13–175.91，confidence0.8410、起止偏差50/70ms；没有拿它做阈值网格或伪装validation。

| 当前7validation默认profile | 原包 | 本版 |
| --- | ---: | ---: |
| 候选数 / 起止均<=50ms一致候选 | 1942 / 404 | 1889 / 413 |
| 候选一致率 | 20.803% | 21.863% |
| 总体F1@50ms | 23.066% | 23.942% |
| 对白/演唱宏域F1@50ms | 19.219% | 20.684% |
| >=3s gold碎片指标 | 191 | 173 |
| IoU未匹配参考比例 | 15.439% | 16.336% |
| 新增明确真句间误合 | — | 5对 |

本版仅更换decoder，ONNX SHA仍为 `e98498381cb3c0c2cd708e4a77d9bd146396c5cc6a2380bb17dd197faab09231`，前端SHA与父包一致。新manifest声明weightsRetrained=false/onnxReexported=false，移除旧frozenTest，新质量状态为validation-only `not_met`。父版本 `artifacts/models/2026.10.23.1/` 保留，候选和生产解码报告为 `artifacts/runs/2026.10.24.1/validation-comparison.json`；完整候选网格、失败探针、负例和固定门审计在 `artifacts/runs/sentence-pause-repair-v1/diagnostics/`。

现有本机偏好指向的run/package已被清理，只将该字段修复到 `artifacts/model`，其他开关与偏好未变，原文件已完整备份。新运行库需要进入Desktop构建并在重新启动应用后生效；没有终止现有GUI或丢弃未保存字幕。物理GUI制作验收不由合成契约或模型输入一致性替代。

本版ML回归132/132通过，运行库65/65（Continuation31、Decoder20、Fixture14）及独立反馈fixture1/1全部通过、0跳过。11个共享合成场景与3个实际反馈/负例场景均按整块、31帧分块、全局偏移三路核对。真实validation前60秒和非对齐局部范围Python/ORT/C#的区间、slot、lane一致，最大候选score差1.19e-7；snap边缘与旧包逐项不变，score误差<=1.49e-7。反馈例9个原始snap边缘同样不变，后句保持独立。原始用例和模型报告没有伪装成独立测试。

Desktop Debug构建成功，0警告/0错误；正在使用的 `src/AegiNext.Desktop/bin/Debug/net10.0/` 中Koumori DLL与库输出SHA均为 `ad4b11d2b965a07b8c86bece802c41016fdba6244a564056a889c9bdd87077cf`。当前GUI PID43305保留，需用户保存字幕后重启加载新程序集。Ruff与两仓库diff检查通过。

验收后将2026.10.24.1完整包发布到固定目录与版本目录，旧固定包在 `artifacts/model.previous/`，父版本目录未变。manifest SHA为 `324271d7c859e6b65e489016e2613cfeb111946b4961557f2a34029aeba2322f`；再次发布返回changed=false，3目录共12包文件的内容、mtime、inode不变。Windows/macOS正式发布入口均正确拒绝该not_met实验包，未对外发布、未commit。完整证据在 `artifacts/tests/2026.10.24.1/{python.xml,publication.json,release-gate.json,runtime/aggregate.json}`。

`training.decoderSourceSha256` 与本版configuration的 `source_code_sha256` 使用同一个ML源码树算法：按文件名排序，对 `src/koumori/ml/*.py` 逐个哈希文件名UTF-8和文件内容，不是单独decoder.py的文件哈希。最终树SHA为 `22baebd7d84f1562bb81d3d21605289ad8e94d894b0d6cae37affa2b82012702`，与manifest精确一致；逐文件清单及作用域在 `source-identity.json`。未重写已发布manifest。

## 2026.10.23.1 版本化重训

入口为 `./scripts/train.sh --version 2026.10.23.1`，版本通过命令参数设置，贯通训练配置、checkpoint、冻结记录、manifest的 `modelVersion` 和 `modelId`。完整数据审计、特征、真实四窗100步过拟合、三种子训练、验证标定、冻结回归评估、ONNX导出和本地固定目录发布均完成；状态见 `artifacts/runs/2026.10.23.1/pipeline.json`。

| 版本路径 | 内容 |
| --- | --- |
| `artifacts/model/` | 稳定的四文件加载目录，更新失败可回滚 |
| `artifacts/models/2026.10.23.1/` | 本版本不可变模型包 |
| `artifacts/corpora/2026.10.23.1/` | 本版独立语料、70份校验PCM、完整指纹和隔离审计 |
| `artifacts/prepared/2026.10.23.1/` | 本版特征和仅train计算的归一化参数 |
| `artifacts/runs/2026.10.23.1/` | 完整训练配置、断点、标定、冻结评估与导出原件 |
| `artifacts/tests/2026.10.23.1/` | 本版数据溯源、单测、同条件对照、运行和发布验收 |

当前划分train/validation/test分别54/7/9录音、53/7/9组、11,220/1,561/1,226标签；讲话/演唱标签为9,547/1,673、1,197/364、1,188/38。62份完整、8份部分已校，标签全部完整落于known范围，unknown不充当已标注背景；69组无跨split。新旧split矩阵按[当前train,val,test]×[历史train,val,test]为 `[[47,4,3],[5,1,1],[5,2,2]]`。本轮9test来源全部已见，因此冻结记录明确 `independentTestVerified=false`，不能通过重新划分获得新的独立验收资格。

本版配置SHA为 `a55278c2783b3cb9e86bf2f864321de18dc1afb3d850d2a41e0ad0021d1cfaed`，源清单SHA为 `ba39b2a01d90f2bef5ac929ad165c870d403d036f03d817148fa1ca6811ab938`，历史审计SHA为 `2a9bc1300c4a849a9bcd91d43191eeb63bd7abec0d7bbe13cdf25618241b95de`，ML源码SHA为 `9746b4e54aa7c24ae94f307afa24819a1cc1d2334c16d4373482a3a5457c12c9`。阶段边界和发布前均验证输入/源码身份；历史包缺失来源证据时保守拒绝独立验收。相同版本的已完成finalize复用原包，避免benchmark计时产生不同manifest。

训练为MPS、batch8、完整4,863窗口/epoch、验证593窗口、v1损失、80轮上限、patience10；真实四窗过拟合损失0.26043→0.02216。断点内嵌独立复制的最佳权重，last/best使用原子替换，resume可从last恢复缺失、截断或陈旧best。相关异常与前端/版本/源码漂移用例均已验证。

| seed | 实际轮数 | 最佳validation loss | validation宏域F1@50ms |
| --- | ---: | ---: | ---: |
| 17 | 20 | 0.07245992 | 19.219% |
| 29 | 20 | 0.07242417 | 17.280% |
| 43 | 14 | 0.07387772 | 15.581% |

验证选择seed17，模型ID为 `koumori-tcn-2026.10.23.1-f475fc67-s17`，manifest SHA为 `8705be440ccb76b7a58ec51c56b08ca078b1e46b0d6a82c6204f080fbdf11aa1`。generation配置与旧修复包相同：min150ms、gap50ms、paired及coverage/start/end=0.5；新吸附阈值start0.5/end0.4，标定状态为 `insufficient_quality`。导出PyTorch/ORT最大绝对误差为2.68e-7，CPU单线程每1024输出帧暖中位7.91ms，不含前端和媒体解码。

旧修复包和新包在当前同一7条validation、各自frontend与原始default配置下实际ONNX CPU对照：候选数1,999→1,942，候选金标一致率18.759%→20.803%，一致召回24.023%→25.881%，IoU漏句14.926%→15.439%，不足200ms候选62→104、不足500ms256→292。起点吸附精度92.72%→84.39%、覆盖12.65%→72.19%；终点精度100%→64.64%、覆盖0.056%→69.35%。旧终点仅7次接受、1个独立边缘；新吸附恶化率起点6.32%、终点13.61%。本轮没有重新调参或根据test选择方案；新test仅作一次冻结回归，分域数值目标也未通过，质量保持 `not_met`。

上述收益不足以支持自动替换本机修复包。新版本以固定目录实验模型交付，本机 `Koumori.ModelDirectory` 继续保留 `artifacts/runs/subtitle-timing-repair-v2/package`。工程产物完整与预测质量验收分别记录；未声称短碎片和吸附质量已解决。Windows/macOS发布入口均正确拒绝本版未达标模型。

数据/训练相关回归132项通过（ML104、受影响数据28），Ruff、shell语法与从其他工作目录启动脚本的检查通过。证据为 `python.xml`、`dataset-history.json`、`validation-comparison.json` 和 `release-gate.json`，均在本版本tests目录。

首次交付后再次实际运行相同完整入口，退出0并返回 `changed=false`；3个目录共12个包文件的内容、mtime、inode不变，3个种子的last/best/epoch日志、配置和选择结果也不变，轮数仍20/20/14。冻结评估内容与原包精确一致。三seed断点内36个best tensor均与best.pt严格相等，最佳轮数为10/10/4，与原始最低validation loss轮次一致。证据见 `publication.json` 和 `pipeline-resume.json`。本次没有commit，既有源码改动和旧模型/历史报告均保留。

新包实际加载后的C#运行库33项、第二媒体额外1项trained parity、桌面Koumori/关闭流程56项全部通过，均0失败、0跳过。后者包含6项真实native+ORT会话，覆盖取消、切模型、保存失败恢复、应用与一次Undo。此前不依赖新包的32项契约及两条真实AAC的PCM检查也通过。本轮没有新增或修改产品C#代码，仅复用既有入口验收本版模型。

当前validation的48k AAC `rec_3e5d796c6bbbfcb4` 与44.1k AAC `rec_bdf34fc2c5335618` 各前60秒的PyTorch CPU/ORT最大绝对误差均5.37e-7，混合容差失败0；三个profile的generation/snap门槛逐帧判定、各slot峰位置，以及完整/非对齐局部范围候选和边缘完全一致。导出器的相对误差告警位于约1e-8的近零概率，未影响任何实际门槛；详细数值在 `runtime/python-pytorch-onnx-summary.json`。

两条原压缩媒体分别181.333333s、286.302041s，与本版训练PCM逐样本最大误差0，4个乱序缓存窗口均lag0/gain1。新包分别产生62候选/114边缘、68候选/130边缘；整段及各4个缓存窗口对训练PCM输入的同模型结果，missing/extra、时间位移、score差均0，候选严格相同。这验证媒体到模型运行链一致，不是ASS制作质量验收。TRX、输入SHA和整段/缓存报告均保留在 `artifacts/tests/2026.10.23.1/runtime/`。Windows物理GUI、macOS物理手势与安装器生命周期未在本轮执行。

运行汇总为 `runtime/runtime-summary.json`：新包分组33+1+56+1共91次测试执行全部通过（分组统计，不计入前置32次契约和2次PCM检查）；实际三个profile共540,000次门槛判定差异0，72组峰列表完全一致，ML源码和stable/history包身份复核不变。

## 需求与存储边界

- 监督来源是人工校对过的 ASS，学习原样本的断句、起止、留白和重叠。
- 不用 VAD 改写金标，不生成字幕文字；首版没有 ASR/文本对齐，也不包含已取消的独立多人复核工具。
- 原始 `/Volumes/Data/Home/aegi/Samples/切片/` 保持只读。
- 筛选副本、音频和清单在本仓库 `data/`；特征、权重、模型、报告和测试结果在 `artifacts/`；依赖与缓存位于 `.venv/`、`.tools/`、`.cache/`。
- 产品源码修改位于相邻 AegiNext 仓库 `/Volumes/Data/Home/OpenSource/aegi-next`，该仓库保留正常构建输出。
- 2026-10-23 用户授权全部阶段连续执行，随后要求提交本轮源码、测试与文档；未对外发布。

## 阶段与交付状态

| 阶段 | 状态 | 证据 |
| --- | --- | --- |
| 原件调查、ASS 恢复、媒体配对和溯源 | 完成 | `data/inventory/`、`data/selected/` |
| 来源分组与训练/验证/测试隔离 | 完成 | `data/manifests/`、`artifacts/reports/corpus_integrity.json` |
| float32 PCM 与 Python/C# 特征契约 | 完成；87 条录音逐样本一致 | `artifacts/tests/native-pcm-corpus-audit.json`、固定跨语言 fixture |
| 三种子正式训练与冻结测试 | 完成，质量未达标 | `artifacts/runs/training-v1/` |
| CPU 推理、设置、时间线和自动打轴窗口 | 已实现并构建 | AegiNext 源码、定向测试和 UI 捕获 |
| 正式质量验收 | 未通过 | `quality-acceptance.json` 的 `not_met` |
| Windows/macOS 实机交互验收 | 尚未完成 | 已做包架构检查；不能等同于物理平台验收 |

## 历史首轮冻结语料

| 划分 | 来源组 | 音频 | 金标句 | 讲话 / 演唱 | 已知覆盖时长 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 66 | 69 | 11,951 | 10,229 / 1,722 | 53,630.739 秒 |
| validation | 10 | 10 | 1,642 | 1,278 / 364 | 6,498.232 秒 |
| test | 8 | 8 | 1,602 | 1,376 / 226 | 6,635.615 秒 |

总计 84 个来源组、87 段音频、15,195 句，已知时长比例为 80.3281% / 9.7331% / 9.9388%。来源、时长和讲话/演唱标签分布共同决定划分，未依据模型测试结果划分。训练保留 76.6% 演唱标注时长。

保留 321 对真实重叠，最大并发为 3。106 份已校原件已完整复制并校验 SHA256，23 份旧版重复稿只保留溯源。4 个超出媒体尾部、无法完整观察的末句被排除；1 份已校稿缺少对应长度的视频版本，没有强行配对。详情见 `artifacts/reports/corpus_issues.json`。

音频契约为 `pcm-f32le-media-zero-v1`：16 kHz 单声道 float32、媒体零点为样本 0、保留音轨前导延迟与容器尾静音、精确帧数 `round(duration × 16000)`。不截幅大于 1 的混音振幅。正式特征位于 `artifacts/runs/prepared-f32/`；已删除废弃 S16 特征缓存，避免误用。

## 历史首轮训练与质量

模型为 203,529 参数的多槽 TCN，输入 log-mel、log-RMS 和谱变化率，以 PIT 处理 3 个匿名槽。每轮按完整训练窗口数量进行平衡抽样，共 5,273 次；验证集 641 窗。三个种子 17/29/43，最多 80 轮，10 轮无改善早停。实际分别完成 21/21/20 轮，验证集选择 seed 43。正式四窗过拟合检查为 100 步，损失从 0.21393 降至 0.01373。

模型包：`artifacts/runs/training-v1/package/`，包含 ONNX、前端配置、解码配置和 SHA256 manifest。冻结输入见 `evaluation-freeze.json`；逐录音结果见 `frozen-test.json`，质量判定见 `quality-acceptance.json`。

| 冻结测试指标 | 讲话 | 演唱 | 目标 |
| --- | ---: | ---: | ---: |
| 自动生成候选金标一致率，起止均 ≤50 ms | 7.54% | 10.35% | ≥80% |
| 起点吸附精度 / 覆盖 | 94.62% / 13.84% | 91.86% / 4.76% | ≥95% / ≥60% |
| 终点吸附精度 / 覆盖 | 无接受候选 / 0% | 100%，仅 14 次 / 0.77% | ≥95% / ≥60% |

这些是机器金标一致性指标，未声称人工制作观感通过。吸附报告使用固定 250 ms 搜索范围，桌面实际另受 8 DIP 限距影响。所有正式分域指标均使用部署的 default profile；不能用金标类别为每段选择更有利的 profile。

首轮验证诊断显示过度分句和终点精度是主要问题。能量基线不能保留样本中的完整制作习惯。后续成对边缘解码只作验证集消融，原始测试与模型包保持不变。固定阈值实验中，讲话预测数 3367→3181、金标一致率 13.22%→14.21%；演唱 1248→1110、4.09%→5.68%。改进仍很有限。诊断另发现验证集 coverage 连通段中 55.9% 不超过 50 ms，而训练金标最短讲话 150 ms、演唱 450 ms；后续修正以这份样本证据为依据。9 组合验证选择最短候选 100 ms、最大微孔 50 ms，并保护成对边缘证据：预测数 5104→2155，一致率 10.09%→24.08%，一致召回 31.36%→31.61%，IoU 漏句率 4.63%→8.34%。该包仅有验证集结果，仍标记 not_met，路径为 `artifacts/runs/microcoverage-validation-v1/package/`。

旧版训练命令在三轮训练结束后自动运行了测试，早于解码消融完成；此时序已如实保留。现在命令拆分为 `train` 与 `finalize`：前者只访问训练/验证集，后者显式冻结方案、执行测试并导出。已有冻结记录的目录禁止重新训练覆盖。新候选不能再把已经看过的测试集宣称为未见数据。

## 产品行为与验证边界

设置的“自动打轴”页提供总开关与本地模型目录；默认关闭。时间线提供模型吸附 toggle，同类边缘吸附、普通吸附同距优先、Alt 临时关闭、Classic Shift 反转。Classic 模式即使 toggle 关闭仍准备候选以支持 Shift。拖动期间固定候选快照，推理不进入鼠标移动路径。

“字幕 → 自动打轴…”生成空字幕候选，可勾选、改秒数和试听，再按重叠自动分配匿名新轨道；整批一次 Undo。媒体、模型或全局启用状态变化会取消旧推理，过期预览不能写入。窗口关闭取消其分析和试听。

模型的 PCM 来源使用独立解码器和磁盘前缀缓存，不占用播放队列。为避免 AAC 解码历史和重采样相位改变模型输入，从媒体开头顺序解码，并按需增长缓存；后续随机窗口只读已有前缀。内存保持有界，缓存每小时约 220 MiB，取消单次任务可复用已写入的前缀，切换媒体和关闭工作区会释放缓存。首次请求靠后的窗口可能需要较长的前缀解码，UI 后台任务仍可取消。

训练的 FFmpeg `async=1` 时间戳规则通过 `AudioTimestampPolicy.FFMPEG_ASYNC_ONE` 显式传入模型解码器；默认解码仍保留真实媒体间隙。修复同时涉及 AAC 部分 priming 的 packet time base、可恢复坏包和有界静音补偿，不能把模型规则全局应用到播放与波形。

初期审查发现并修复了三类问题：非整毫秒媒体末尾显示取整误挡应用、Classic 关闭 toggle 后无候选、媒体切换未及时撤销旧推理。关闭保存失败后会保留可继续使用的 analyzer 和门锁。

真实预解码 60 秒 PCM 的特征、ONNX、解码链路在本机 ARM64 CPU 的暖中位耗时为 53.83 ms（不含媒体解码）；3 个真实训练窗的 PyTorch CPU/ORT 最大绝对误差 2.98×10⁻⁷。数据单测 22 项、ML 单测 30 项通过。

最终桌面统一回归为 243/243 通过，0 跳过、0 失败。其内包含 6 项真实 native+ORT 会话组合用例和 6 项缓存用例，验证加载成功后关闭保存失败恢复、推理中媒体/模型/全局开关变化后的取消与再运行、实际 Session.Apply 分轨与一次 Undo、过期预览拒绝且零修改。会话用例采用契约模型，另外单独执行了真实训练模型的输入对照；两者都独立于字幕预测质量验收。取消→重试→切模型复用了同一缓存文件，前 64,000 字节保持不变；换媒体后旧缓存被删除。

其后补入领先静音滤波边缘修复，并重新构建、确认 native 产物与 Desktop/Tests 复制库 SHA256 一致，再运行受影响的 14 项真实会话、缓存和 PCM/模型对照：14/14 通过，0 跳过。该轮没有修改设置、快捷键或 UI，未重复无关用例。

显式模型时间戳策略下，87 条录音的全片 PCM 最大误差与 RMS 均为 0，起点/中段/尾部共 261 个窗口的最佳偏移为 0、增益为 1。三条代表录音的真实模型全片和倒序窗口输出，与训练 PCM 输入的候选数、时间边缘和评分完全相同。报告中的 reference 是同模型读取训练 PCM 的输出，不是 ASS 金标；这验证运行链一致性，不表示模型预测正确。

18 项媒体音频回归通过，包含 AAC 部分 priming、微小时间戳累积、坏包恢复、lacing 和长片波形。新增 50 ms 间隙对照证实默认解码保留间隙，只有模型显式请求的策略按 FFmpeg async=1 合并。还覆盖音轨比容器晚 500 ms 且立即起音的滤波边缘，分别以容器 0 和 +2 秒为原点：领先静音由模型的原生重采样器有界注入，缓存按绝对 PTS 减容器原点定位，不重复偏移。另有 21 项 Koumori 运行库/跨语言契约测试、9 项本轮 UI 用例通过。

主要验收记录：

- `artifacts/tests/final-desktop-regression/koumori-final-desktop-regression.trx`：最终 243 项桌面回归。
- `artifacts/tests/final-native-session-regression/koumori-final-native-session-regression.trx`：最后原生修复后的 14 项会话与真实模型回归。
- `artifacts/tests/native-pcm-corpus-audit.json`：全库 87 条真实音频一致性。
- `artifacts/tests/native-pcm-cache-{48k,44100,ce}.model.json`：真实模型全片与随机读取对照。
- `artifacts/tests/media-audio-regression/`、`artifacts/tests/runtime-parity/`：原生音频与推理库记录。
- `artifacts/tests/data-final.xml`、`artifacts/tests/ml-final.xml`：22 项数据与 30 项 ML 用例。
- `artifacts/tests/koumori-ui-classic.trx`、`artifacts/ui/`：本轮 UI 用例和布局捕获。

已验证的证据包括数据完整性审计、数据/训练单测、真实 Python/C#/ONNX 一致性、桌面与 UI 定向回归、原生音频合约和既有媒体音轨回归。UI 截图在 `artifacts/ui/`，属于 headless 布局检查。

运行目标为 Windows x64 和 Apple Silicon macOS 14+。ONNX Runtime 1.31.0 的原生包架构和 macOS 最低系统版本已检查；Windows 物理运行和完整安装包生命周期未执行。正式发布入口已用真实未达标包验证，两个目标平台均正确拒绝，结果在 `artifacts/tests/trained-package-release-gate.json`。

## 2026-10-23 碎片字幕与吸附失效修复

本机原配置启用Koumori与模型吸附，目录指向旧 `training-v1/package`；问题不来自开关关闭。旧包允许10ms候选，缺少微孔桥接/成对内部切分；旧终点标定只接受7/13122次验证探针。产品调度在视口采样范围发生微小变化时立即清空候选并重置350ms等待，手势又会冻结这份空数组。

Python/C#同步修复无效内部切点仍推进导致的区间丢失，以及媒体尾部、分析范围裁剪后未重新检查最短时长。新默认100ms/50ms/paired，常规标定比较100/150ms与0/30/50ms；旧包显式参数保留兼容。跨语言新增7场景小型fixture，包含150ms真短句和重叠，不改写旧ONNX夹具。

桌面按完成范围和pending范围复用候选，1024帧块对齐并预取1秒；扩展期间保留同上下文候选，媒体/模型/项目变化立即取消、清空并取消旧手势。工具提示区分Idle、Analyzing、Ready、ReadyEmpty和Failed，显示仅起点/仅终点可用，并支持中英日实时切换。8 DIP/最大毫秒数双限距、普通边缘等距优先、Classic Shift/Alt和固定手势快照保持一致。

平衡边缘损失通过有限梯度、掩码、PIT及真实100步过拟合检查后，按完整5273窗口/epoch训练三种子，17/29/43分别21/15/16轮早停。宏域F1分别17.85%/16.52%/18.68%；新权重增加唱段过切分，整体未优于旧权重加制作解码，因此没有部署。损失实验保留为显式 `--loss-objective pit-balanced-edge-classes-v2`，默认仍使用验证更好的v1损失，断点禁止跨损失版本静默续跑。

最终本地实验包 `artifacts/runs/subtitle-timing-repair-v2/package/` 使用旧seed43、150ms最短候选、50ms微孔桥接及paired，并保留原有严格snap门槛。验证最短标签440ms，训练150–200ms只有7条；150ms边界由合成契约用例保障，不能声称本轮真实验证已经验证该稀有短句群。

| 同一10条验证录音、default profile | 原本机包 | 修复包 |
| --- | ---: | ---: |
| 候选数 | 5431 | 2068 |
| 不足100ms | 2737 | 0 |
| 不足200ms | 3119 | 63 |
| 不足500ms | 3433 | 224 |
| 起止均≤50ms的一致候选 | 496 | 520 |
| 候选一致率 | 9.13% | 25.15% |
| 一致召回 | 30.21% | 31.67% |
| IoU未匹配参考比例 | 2.98% | 8.40% |

这不是独立测试结果。没有再访问旧test音频，两个新包均保留 `not_met`；发布入口对Windows/macOS均正确拒绝。现有旧模型终点门槛0.5虽覆盖59.68%，精度仅73.44%且恶化10.34%；0.9精度100%但覆盖0.053%。新权重同样没有95%/60%的可行点，因此没有通过降低门槛制造“吸附已修好”的结论。缓存和空状态已修复，可靠终点覆盖不足仍是模型限制。

本轮受影响ML回归50项通过、Ruff和两仓库diff检查通过；运行库含跨语言及真实模型验证33项通过，UI11项通过。真实validation样本 `rec_80373e93ce733093` 的原生PCM与训练PCM逐样本最大误差0、缓存乱序窗口gain1/lag0，原先门控的8项native/session全部通过。会话使用确定性fixture模型验证取消、保存失败恢复、前缀复用、应用与一次Undo；真实旧包和修复包另行验证PCM/模型一致性，不混同预测质量。

ONNX导出器的相对误差告警来自接近零的概率；独立绝对/相对混合容差门禁通过。真实60秒所有窗口PyTorch/ORT最大绝对误差≤5.37e-7，全部generation/snap门槛判定、边缘峰位置和候选边缘一致；真实PCM的C#与Python候选、slot、lane一致。详细证据：

- `artifacts/runs/subtitle-timing-repair-v2/comparison-summary.json`、`decision.json`、`validation.json`：选择依据、时长分布和质量限制。
- `artifacts/runs/subtitle-timing-repair-v2/native-parity/`：实际部署候选的跨语言/ONNX验证。
- `artifacts/runs/subtitle-timing-v2/`：三种子训练、明确拒绝的新权重及对照诊断。
- `artifacts/tests/subtitle-timing-v2/ml.xml`、`native-session/`、`release-gate.json`：ML、真实会话、发布门禁。

本轮未执行Windows物理GUI、macOS物理鼠标/触控板交互或安装器生命周期验收。Headless真实指针测试、原生音频及ORT一致性不等同于人工制作质量验收。

最终修复包还通过159.1333125秒整段原压缩媒体及4个缓存窗口：原媒体/训练PCM均产生67个候选、5个吸附边缘，所有窗口的边缘位移、分数差、missing/extra均为0，候选完全一致。本机 `preferences.json` 已仅将 `Koumori.ModelDirectory` 切换到该修复包，其他偏好逐项核对保持一致；原文件完整备份为 `artifacts/local-backups/preferences-before-koumori-repair-v2.json`，切换与manifest SHA记录在 `artifacts/runs/subtitle-timing-repair-v2/activation.json`。旧模型包、冻结测试和原始媒体均未覆盖。

## 2026-10-25 离线上下文融合与正式联合校准

用户确认自动打轴和AI粘滞同时优化，并允许更大离线模型/更长分析时间，后续“执行全部”覆盖逐步等待。已实现固定MIT Whisper-small音频encoder、canonical30s前端、FP32 ORT缓存、零初始化残差融合头、严格来源的训练/校准与schema2 C#双图推理；旧schema1保留兼容。完整结构与契约见 `docs/contextual-model-v2.md`。

缓存61条train/validation、6962core、10,950,286,976字节，首次1369.47秒，完整校验复用6.05秒且payload/corpus字节与mtime/inode不变。未读取test音频/特征。`.24.8`固定snap实验12轮仍为`parent_retained`，没有改写；独立`.25.1`对全部12个原checkpoint做新有限联合校准并选择epoch5。最终实际CPUORT全7validation与2审核train回放均通过原八门、speech/singing域门及完整反馈，source checkpoint/输入/所有192产物和导出76个模型权重均有独立实核。

按录音平均F1@50ms 18.9198%→24.3049%，MeanIoU 0.744249→0.756227；raw start P/R/F1 51.6722/71.6525/60.0438→59.6688/72.9589/65.6480%，raw end 33.0604/55.0649/41.3155→34.5825/55.1299/42.5031%。终点recall只多849−848=1个匹配，不能声称大幅改善。截图目标句精确恢复23.72–31.02，下一句31.02–33.51，旧长句170.19–175.98；当前句真实首尾保留、句内假峰0，相邻反例不误合。审核反馈属于已暴露train，模型独立质量仍`not_met`。

本次ML320、C#core114、正式逐core概率1、Desktop真实包9、Pester10全部通过、零跳过。真实181秒音频及23秒独立EOF，C#全概率最大8.165836e-6满足原1e-5/1e-4门；五类分析范围sample/slot/lane一致，FFmpeg PCM差0、103个模型边界位移/score差0。项目打开后整段后台task成功、progress1、文档未变；取消/切换/恢复/Undo通过。非人工GUI验收，也未做Windows物理机或安装器验收。

已通过事务publisher安装本地实验版`2026.10.25.1`（schema2、七文件、355,363,357字节）；当前稳定目录`artifacts/model`，上版`.24.1`在`artifacts/model.previous`，不可变历史在`artifacts/models/2026.10.25.1`。重复发布`changed=false`，重复校准只校验复用、不重推理或导出。Manifest SHA为`f37ca0740def07516cf30da7281f50d8e6a076ff5994387afe9b70c9c23f189c`。设置启用/吸附/250ms/稳定目录已只读核对，无需修改。Debug/Release新构建已更新；未commit。

证据：`artifacts/runs/2026.10.25.1/`、`artifacts/tests/contextual-20261025/`与桌面仓库`artifacts/tests/koumori-context-20261025/`。
