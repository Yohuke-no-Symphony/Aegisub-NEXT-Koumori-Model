---
name: aeginext-koumori-import
description: "将视频与人工校对 ASS 添加或按授权修订到 AegiNext Koumori 样本库。用于自然语言请求导入样本、登记已校片段或替换现有样本的校稿，调用项目 AddSample 工作流并保留来源与校对覆盖；不负责模型训练。"
---

# AegiNext Koumori 样本导入

使用训练项目现有 `pwsh ./scripts/koumori.ps1 AddSample` 完成导入。用户已经要求导入、配对文件和校对覆盖明确后，直接执行；不要再确认可合理推导的标题、默认 domain 或命令。不要另写配对、复制、ASS 重写或登记事务的 Python 实现。

## 定位项目与输入

- 从用户指定目录、当前工作目录及其父级定位训练项目，同时确认存在 `scripts/koumori.ps1`、`scripts/Koumori.Workflow.psm1`、`configs/corpus.json`。已安装 Skill 的目录不是训练项目根目录；不要硬编码任何成员的机器路径。
- 读取上述脚本的 `AddSample` 分支；行为细节以项目当前 `src/koumori/data/register.py` 为准。源目录和清单由配置决定，不在 Skill 内假设固定的 `source_root`。
- 接受现有 `.mp4`、`.mkv`、`.mov`、`.m4v` 视频与 `.ass` 字幕，扩展名大小写不敏感。优先使用用户明确给出的文件；一个文件可以唯一匹配到同目录同名伙伴时，自动发现。多份候选有歧义时列出冲突，不擅自选“最新版”或改名原件来强行匹配。
- 标题优先采用用户提供的名称，否则从视频文件名或可识别的标题目录推导。自动推导时去掉扩展名，整理为 Windows/macOS 可用的目录名；用户提供的标题、最终便携性、碰撞和既有样本标题由后端校验，不为可推断标题单独追问。
- `domain` 默认 `unknown`，不必询问。仅按用户明确声明选 `speech`、`singing` 或 `mixed`；`speech`/`singing` 会统一覆盖区间类型，`mixed`/`unknown` 保留 ASS 样式的区间判定。不要仅凭文件名推断类型。

## 必须明确校对覆盖

只有用户明确说明“全片已校对”“整段视频都校完”等覆盖事实，才传 `-FullyChecked`。文件名带“已校”、ASS 的最后一条事件、已有字幕的时间跨度，都不能证明全片已校。

用户给出已校时间范围时，用 `-CheckedRanges <JSON文件>`；文件内容为视频原始时间轴上的秒数数组，例如：

```json
[{"start": 0, "end": 120}, {"start": 180, "end": 240}]
```

可以将用户明确给出的“0–2 分钟、3–4 分钟”等换算为该格式，在项目 `artifacts/sample-import/coverage/` 下以唯一名称保存 UTF-8 JSON。已有范围文件可直接使用。区间须为有限数字且 `0 <= start < end`，不得超过媒体时长；范围外保持未知，不能视作无人声负标签。不要从 ASS 事件自动补全未声明的范围。

`-FullyChecked` 与 `-CheckedRanges` 二选一。若覆盖信息仍缺失，只补问：“这是全片已校，还是只校了部分区间？部分区间请给出起止时间或范围 JSON。”拿到必要事实后继续，不追加一次导入确认。校对覆盖是编辑声明，不代表声学边界或模型质量已验收。

## 执行现有工作流

从项目根目录运行 PowerShell 7.2+，使用 `-NoProfile -NonInteractive -File`；依赖 `uv`、`ffmpeg` 和 `ffprobe`。可检查当前 PATH 与标准安装目录；缺依赖时报告具体工具，不擅自执行全局安装或改永久 PATH。

进程参数必须作为独立 argv 传递，工作目录设为项目根目录。全片已校的参数形状为：

```text
[pwsh, -NoProfile, -NonInteractive, -File, <项目根>/scripts/koumori.ps1,
 AddSample, -Video, <视频绝对路径>, -Ass, <ASS绝对路径>,
 -Title, <标题>, -Domain, unknown, -FullyChecked]
```

部分已校时，用 `-CheckedRanges, <范围JSON绝对路径>` 替换 `-FullyChecked`。这里传普通文件路径，`@路径` 是项目脚本转换成 Python CLI 参数时才添加的。

使用工具的参数数组或 `ProcessStartInfo.ArgumentList` 等字面调用；若工具只接受 shell 文本，将输入作为项目内 JSON 数据交给固定的 argv 启动器读取。不要把路径、标题或 `$()` 等输入拼入 shell 表达式，不使用 `Invoke-Expression`。保留中文、空格、引号和美元符号。

只有用户已明确授权替换这个视频现有的 ASS、校对覆盖或 domain，才加 `-ReplaceAss`。普通“添加样本”的授权不包含修订；遇到已登记内容冲突时说明原因，不能自动重试加此开关。已有视频保留原标题目录。

执行时流式读取 stdout 和 stderr，并将日志仅保存到项目 `artifacts/sample-import/logs/`，文件名保持唯一。辅助 JSON、日志和中间文件都留在项目内。长视频允许持续运行，不因一般时长阈值擅自终止。

## 保持的数据语义

- 输入视频和输入 ASS 不修改、不移动、不重命名。视频按内容 SHA256 生成 `nano_<前12位哈希>` 稳定短名，项目内视频和 ASS 同目录同名；ID、配对证据和碰撞由后端管理。
- 项目内 ASS 副本由后端更新媒体头引用指向同名视频；原 ASS 会归档留痕。原 `Dialogue:`/`Comment:` 事件行、顺序、时间和内容保持，不去重、不平移、不裁切、不重新卡轴。
- 修订由后端保存旧 ASS、旧条目及旧清单到来源记录，保留人工校对和配对证据。不手改活动清单、历史数据集、模型或训练产物。
- 不自动触发 prepare、训练、模型安装、清理或 Git 提交。导入成功不表示已有 prepared 数据或模型已经更新。

## 核验与反馈

stdout 在最终结果前包含 `Write-Host` 的描述与 uv 参数行，不能将整段输出直接当作 JSON。提取唯一完整的最终 JSON 对象，同时核验进程退出码；非零退出永远不报成功。

退出码为零且 `status` 为 `registered`、`revised` 或 `unchanged` 才能成功。将结果 `video_path`、`ass_path`、`manifest`、`registration_provenance_path`（如有）按项目根目录解析，确认路径位于项目内且对应文件存在；结果路径不是相对 `source_root`。报告状态、实际样本路径、覆盖声明、domain、日志和来源记录，并明确本次没有自动准备特征或训练。

失败时保留日志，转述后端具体原因；不绕过校验、不直接复制原件补齐、不手删锁或事务文件。发生中断或输出不完整时，说明登记可能已经提交。用户主动取消时立即停止，不自动重试；只有后来用户明确要求继续才恢复。仅普通输出或 I/O 失败、且用户仍授权完成导入时，可按相同参数有限重试一次，由后端恢复事务并返回 `unchanged` 等确定结果。重复失败就停止并报告，不能无限重试。

## 自然语言调用示例

- “用 `$aeginext-koumori-import` 导入这对视频和 ASS，整段已校完。”——自动推导标题，默认 `unknown`，使用 `-FullyChecked`，直接导入。
- “把这段视频和校稿加进去，只校了 00:30–02:00，内容是讲话。”——保存用户声明的 `[30,120]` 秒范围，使用 `speech` 与 `-CheckedRanges`。
- “这是已经登记视频的新校稿，允许替换，整片已校。”——保留已有标题，明确使用 `-ReplaceAss -FullyChecked`，由后端归档旧稿。
