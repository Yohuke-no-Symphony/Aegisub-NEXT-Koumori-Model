# 双轴标注与短句实验

[English](phrase-review.md) · [返回使用说明](../README.zh-CN.md)

字幕在停唱后多显示了半秒，怎么办？保留原来的字幕时间，在「困难样本」中按实际声音标出结束时间。两条时间轴共用同一份音频，可以分别评估字幕编排和真实发声边界。

| 数据 | 作用 |
| --- | --- |
| 编排轴 `editorial` | 来自已校 ASS，保留作者安排的显示时间和分行 |
| 声学轴 `acoustic` | 记录人工听到的发声区间，可以只标几句 |
| 独立端点 `edges` | 仅记录听清的句首或句尾，另一侧保持未知 |
| 断点 `boundaries` | 记录某个声部在某一时刻应切分、续接或保留重叠 |

短句实验只训练一个小型断句模型。它读取已验收模型的输出，在对白和演唱之间自动调整断点判断。原打轴模型、吸附模型、ASS 和已安装的模型包保持不变。

## 1. 选择已准备的版本

先按 [README](../README.zh-CN.md) 安装工具、导入已校样本，完成分析和特征准备。按[基准与同源审计说明](generation-refinement.zh-CN.md)配置 `data/generation.json`。下文从仓库根目录运行，将 `trial-01` 换成已准备的版本名。先检查基准，只有缺少同版本上下文时才执行第二条命令。

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs check-baseline --version trial-01
pwsh ./tools.ps1 -Target Cli -ToolArgs context --version trial-01
```

分析和训练会核验基准包、数据划分、语料和编码器。若有不匹配，先核对隔离清单、同源组和版本，按需重新准备数据与上下文。试听还需要在 `PATH` 中找到 `ffplay`。

## 2. 听一段，复核一条

运行 `pwsh ./tools.ps1`，打开「困难样本」。

1. 选择已准备版本。若显示「先提取上下文」，点击并等待完成，再点击「分析困难样本」。已有分析结果时可直接「读取列表」。分析只在训练集查找漏检、多检、边界偏移、疑似误切或误并、弱人声和重叠。
2. 用空格组合项目、场景、复核类型或编号。搜索「演唱 断点」可直接筛出附近有可调整断点的歌曲片段。「对白 区间」适合核对整句起止。选中一条，先听「含前后 1 秒」，再用「试听区间」检查开头和尾音。两种试听均使用准备好的原始 WAV，前后文不计入保存区间。
3. 调整开始、结束、断点和声部。时间从整份媒体零点起算，单位为秒，小数用英文句点。声部 `slot` 从 0 开始，标识模型通道。切分、续接、重叠的断点必须落在所选区间内，可以等于起点或终点。
4. 根据听感选择一项。保存后队列刷新。取消「只看待复核」可重新选择同一条并改判，新决定会替换该条旧决定。

先搜索「代表 演唱」。队列按同源组轮换，优先选取弱尾、句尾偏晚、疑似连句、疑似误切、句首偏差或漏检，以及原预测接近已校时间的对照。首批最多 72 段演唱，另选 24 段对白、短回答和重叠片段。某类不足时，工具会从其他类别补足。多条录音来自同一场节目时共享同源组配额。

在波形、频谱上查看原区间，用 A/B 试听对比原始区间与建议位置。建议只用于试听，未确认时不产生训练标签。原始范围在 `original_start`、`original_end`，候选位置在 `suggested_start`、`suggested_end`，`evidence` 记录建议的依据。已核实的声部和时间由人工决定。

| 选择 | CLI 值 | 何时使用 |
| --- | --- | --- |
| 确认声学区间 | `acoustic` | 能听清一整句的开始和结束，只确认这句 |
| 仅起点 | `start` | 只确认开始框中的时间，结束和断点只供定位 |
| 仅终点 | `end` | 只确认结束框中的时间，开始和断点只供定位 |
| 切分 | `split` | 断点两侧是独立短句 |
| 续接 | `join` | 两侧属于同一句，例如长音中间的短暂停顿 |
| 重叠 | `overlap` | 同时听到不同声部，禁止把此处当作单声部的切分或续接训练样本 |
| 忽略 | `ignore` | 无法可靠判断，标记已处理，不添加声学或断点标签 |

队列的 `kind` 描述疑点，`decision` 记录人工结论。例如 `kind=split` 表示模型可能切碎了一句，听到连续长音时应选 `join`。若仍需再听，可保留待复核。

同一条先选「仅起点」再选「仅终点」会替换前次决定。两端都已确认时请选「确认声学区间」。同源组内的 `annotation_count` 统计人工区间、独立端点和断点决定，`usable_edges` 按完整句两个、独立端点一个计算。切分、续接、重叠和忽略不会增加端点数。实际训练仍会检查声部、边界距离及冲突。

终端用户可运行 `pwsh ./tools.ps1 -Target Cli`，在「新任务」中选择「困难样本分析」。完成后点击「复核」并选择同一版本。终端中的「确认区间」对应桌面上的「确认声学区间」。「显示全部」可找回已处理项。

### 命令行复核

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-analyze --version trial-01
$queue = pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-list --version trial-01 | ConvertFrom-Json
$queue.cases | Where-Object representative | Sort-Object representative_rank |
    Select-Object id, project, domain, action, kind, selection_reason, start, end, time, slot, decision
```

从列表选择一条，核对预测区间 `predicted` 并试听。已有复核结果时，时间字段显示上次保存的值。去掉 `Where-Object representative` 及排序即可查看所有条目。

```powershell
$id = Read-Host 'Case ID'
$case = $queue.cases | Where-Object id -eq $id
if (!$case) { throw 'Unknown case' }
$case | ConvertTo-Json -Depth 4
ffplay -nodisp -autoexit -ss $case.start -t ($case.end - $case.start) -i $case.audio_path
```

只有确认该断点应续接时才运行下例。如需修正区间，可先修改 `$case.start`、`$case.end`、`$case.time` 和 `$case.slot`，再试听一次。

```powershell
$queue = pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-review --version trial-01 `
  --case-id $case.id --revision $case.revision --decision join `
  --start $case.start --end $case.end --time $case.time --slot $case.slot | ConvertFrom-Json
```

`revision` 对整份录音生效。保存后应从返回的 `$queue` 重新选择下一条。若修订号过期，请重新运行 `phrase-list` 并核对变更。若基准或语料改变，需重新执行 `phrase-analyze`。分析队列保存在 `artifacts/experiments/<版本>-phrases/cases.json`，人工标注独立保存在 `data/annotations/<media_sha256>/annotations.json`。录音、音轨、划分或编排轴不匹配时，先核对来源，避免将旧标签套用到另一版本。

新队列的 `evaluation_protocol` 为 `reviewed-overlap-v2`。旧队列标记为 `contained-v1`，重新分析后按新规则生成候选。已确认但不再出现在新队列中的记录可在「历史复核」中找到。「范围不确定」表示候选跨出已校区，现有证据不足以认定误检，此类条目不会进入代表样本。

### 独立盲标

在「独立盲标」中选择训练集或验证集。工具从媒体零点按 10 秒分窗，末窗可较短。只提供原声与自行保存的标注，隐藏 ASS、模型预测、建议、普通复核记录及其计数。盲标可在分析前开始，验证集只能独立听辨，测试集不进入队列。

盲标中的声部编号只在当前窗口有效。同一声音使用同一编号，不需要猜测模型通道。训练与评测按冻结基准核对声部，保持人工标记的时间不变。听到重叠时可以直接标记「重叠」。声部无法明确对应的标注保留为未决。

命令行的读取和保存都要加 `--blind`。先列出验证集窗口。

```powershell
$blind = pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-list --version trial-01 --blind | ConvertFrom-Json
$blind.cases | Where-Object split -eq validation | Select-Object id, project, start, end, decision
```

下面的命令先播放窗口，听清后再输入**整段媒体的绝对秒数**和声部编号。若无法核实整句，可取消操作，或改为 `--decision start` 或 `--decision end`，另一端仍应提供有效试听范围。

```powershell
$id = Read-Host 'Blind case ID'
$window = $blind.cases | Where-Object id -eq $id
if (!$window) { throw 'Unknown window' }
ffplay -nodisp -autoexit -ss $window.start -t ($window.end - $window.start) -i $window.audio_path
$start = Read-Host 'Verified start in media seconds'
$end = Read-Host 'Verified end in media seconds'
$slot = Read-Host 'Voice slot'
$blind = pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-review --version trial-01 --blind `
  --case-id $window.id --revision $window.revision --decision acoustic `
  --start $start --end $end --time $window.time --slot $slot | ConvertFrom-Json
```

确认后，同一窗口还有一个空白条目可继续标注其他句子。窗口处理完毕可对新增空白条目选「忽略」，已保存的句子仍然保留。盲标支持单侧端点、完整区间、重叠和忽略。已听完一个窗口不会自动将其中的未标区间视为静音。

## 3. 可选的批量人工标注

单句确认只提供该声部的正样本。只有人工逐一检查过**所有声部**的范围才能写入声学轴的 `known_ranges`，范围内未标出的部分可视作静音。没有完整检查过的范围时传空数组 `[]`。ASS 全片已校不代表声学轴也已全片检查。

以下 `data/acoustic-labels.json` 示例假设已听完 10–14 秒的所有声部。请换成真实标注。同声部区间不能重叠，同时发声应使用不同声部。`domain` 可省略，或填 `speech`、`singing`、`mixed`、`unknown`。

```json
{
  "known_ranges": [{"start": 10.0, "end": 14.0}],
  "acoustic": [
    {"start": 10.24, "end": 11.87, "slot": 0, "domain": "speech"},
    {"start": 12.06, "end": 13.42, "slot": 0, "domain": "speech"}
  ],
  "boundaries": [{"time": 11.96, "slot": 0, "decision": "split"}],
  "edges": [{"time": 15.21, "slot": 0, "edge": "end"}]
}
```

从仓库根目录使用项目的 `.venv` 运行下面的 Python 代码。示例只向尚无标注的验证录音写入独立人工标注。验证标注仅供评测。批量导入训练标注时选择 `inputs.train`，测试集不接受标注。

```python
import json
from pathlib import Path
from koumori.data.annotations import load_annotations, save_annotations
from koumori.ml.phrase_inputs import load_inputs

root = Path.cwd()
inputs = load_inputs(root, "trial-01")
record_id = input("Validation recording ID: ").strip()
record = next(r for r in inputs.dev if r["id"] == record_id)
labels = json.loads((root / "data/acoustic-labels.json").read_text(encoding="utf-8"))
current = load_annotations(root, record)
if any(current[key] for key in ("acoustic", "known_ranges", "boundaries", "edges", "reviews")):
    raise ValueError("Existing labels require manual comparison")
updated = save_annotations(root, record, revision=current["revision"], **labels)
print(updated["revision"])
```

`save_annotations` 原子替换整批人工标签，保留逐条复核决定。示例中 15.21 秒只核实了声部 0 的终点，周围的覆盖和起点仍为未知。省略 `edges` 时保留旧批次的独立端点，传 `[]` 清空该批端点。修订时应对照原始批次和最新修订号。读取结果已经包含逐条决定，直接整份写回会重复计算同一处标注。

## 4. 运行三个随机种子的实验

声学区间可以只给出相邻断点一侧的证据。例如只核准了前一句，附近的句尾就能单独参与位置训练。后一句的起点和是否需要续接仍然未知。位置校正限于有候选支持的内部边界，每侧最多调整 100 毫秒。没有对应声学标注时，该侧的初始偏移保持为零。编排轴只提供分句关系，不提供位置训练目标。

点击「短句实验训练」或运行下方命令。命令使用已准备的语料和上下文，读取当前人工标签。人工断点和同声部声学标注可独立生效。缺少人工证据时，只有完整落在已校范围内的候选才可使用编排轴学习分句关系。真实重叠、未标注区域及冲突证据不能作为普通负样本。队列条数和实际训练样本数可能不同。

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-train --version trial-01 --device auto
```

若有历史复核资料，可在启动前配置本机的 `data/phrase-feedback.json`。两条路径均相对仓库根目录，分别指向旧版上下文目录和配套的历史反馈清单。将示例路径换成已有文件的位置。

```json
{
  "schema_version": 1,
  "previous_context": "artifacts/context/history-v1",
  "feedback_manifest": "artifacts/feedback/review-v1.json"
}
```

也可在单次运行中同时传入两个参数覆盖本机配置。下面是上一条训练命令的另一种调用方式，任选其一即可。

```powershell
pwsh ./tools.ps1 -Target Cli -ToolArgs phrase-train --version trial-01 --device cpu `
  --previous-context artifacts/context/history-v1 `
  --feedback-manifest artifacts/feedback/review-v1.json
```

未配置历史反馈时仍会完成训练和评测，只保留报告。只提供一个参数或指定无效文件时会报错。

## 5. 看懂实验报告

每次完成的实验写入 `artifacts/experiments/<版本>-phrases/<trial>/report.json`。任务执行成功只表示实验已完成，请查看 `status`。

- `parent_retained` 表示保留当前基准，删除本次实验权重。检查 `trials[].comparison.failures`、`regression.comparison` 和 `feedback` 找出原因。未配置历史反馈时 `feedback` 为 `null`。
- `validation_candidate` 表示三个种子均通过验证，预先指定的首个种子也通过历史回归和反馈复查。只在报告旁保留该种子的 `phrase.onnx`，其余权重删除。实验不会安装或发布模型。

先看 `evidence` 中实际采用的编排、声学和人工断点数量，再比较 `baseline` 和 `trials[].scores`。查看整体、对白、演唱的 F1、区间交并比、覆盖率及误切、误并、漏检、多检。F1 按录音取平均，分别统计 50、100、250 毫秒容差。同一条预测的起止都要命中同一条参考，每条最多匹配一次。通过验证要求编排轴整体 F1@50ms 严格提升，同时满足其余保护条件。

完整的 `acoustic` 指标只统计人工核准的声学范围。若无可计分的范围，该项为 `null`。`acoustic_positive_only` 单列全部已标声学区间的参考数和 250 毫秒命中数，不能据此计算误报率。

`proposal_diagnostics` 估算起止均在 250 毫秒内的命中上限。它固定原始预测边界，只考虑单次切分或续接，不做人工位置修正，并允许互斥方案同时参与配对。这个宽松上限用于找出缺少合适候选的参考句，不参与训练，实际可达到的命中数可能更低。

**历史回归和曾经看过的验证素材只能检验已知问题。** 三个种子检查训练的可重复性。报告中的 `independent_test_verified` 仍为 `false`。若要评估新素材上的效果，应另留从未参与训练、选模和参数调整的独立同源组。
