# AegiNext 人声识别模型包 v1.0.0

包内提供 Koumori、Nemotron 3、CAM++、SOND 和 SV 的运行文件与来源说明。请先安装支持以上模型的 AegiNext。若 **设置 → 语音分析 → 管理模型** 中没有 **重叠发言识别 → SOND + SV**，请先更新主程序。

## 手动安装

完整解压 ZIP 到一个新目录，保留原有文件名。已有同名文件时，先核对版本并备份。模型管理窗口接收解压后的 ONNX 文件。

1. **Koumori**　在 **设置 → 语音分析** 启用 Koumori，选“手动指定”，指向解压后的 `models/koumori` 目录并保留该目录。Windows 便携版也可在退出程序后，把完整的 `koumori` 文件夹放到 `aegi-next.exe` 旁的 `models` 下，再选“内置”。
2. **Nemotron 3**　在“设置 → 语音分析 → 管理模型 → 说话人分段 → 可安装”中选择 Nemotron 3，导入 `models/nemotron3/nemotron3-diar-step-offline.onnx`。
3. **CAM++**　在“声纹识别 → 可安装”中选择 3D-Speaker CAM++，导入 `models/campplus-zh-en/embedding.onnx`。
4. **SOND + SV**　在“重叠发言识别 → 可安装”中点击“导入”，一次选中 `models/sond/sond.onnx` 和 `models/sond/sv.onnx`。两份文件要使用同一发布版本。
5. 检查“已安装”列表和自动打轴设置。打开 **视图 → 语音分析 → 人声识别**，选一段短音频并点击 **开始分析**。第二个标签 **自动打轴** 可单独使用。未登记角色时也能对说话人进行匿名分组。

Nemotron 3 和 SOND + SV 会写到主程序目录下的 `models`，需要该目录的写入权限。CAM++ 由程序写到当前用户的模型目录。仅将整个解压目录复制到主程序旁边，可能导致程序找不到 CAM++。

## 桌面与 MCP 共用的识别流程

Koumori 给出候选时间轴，Nemotron 3 检测发言和重叠区间，CAM++ 匹配角色并聚类，SOND + SV 复核重叠发言。四组模型均需就绪。试听使用原混音，转写另需 Whisper。Koumori 遵循自身设备设置，人声识别中的 Nemotron 3、CAM++ 和 SOND + SV 使用 CPU。

**预计总人数**包括未登记的说话人，留空时自动判断。同一人可以保留多个声纹中心。**本场候选**随角色声库更新，勾选后只限制声库比对范围，其他人仍可匿名分组。留空时使用整个声库。

MCP 调用 `run_speaker_analysis` 时，可传入 `expectedSpeakerCount` 和来自 `list_speaker_profiles` 的 `rosterRoleIds` 数组。请移除旧的 `targetRoleIds` 和 `extractOverlaps: true`。用 `get_speaker_evidence` 中的 `overlapEvidence` 检查重叠区间和候选分数。

## 供后续安装包集成

根目录的 `manifest.json` 列出四组运行文件、每个文件的字节数和 SHA-256。按 `location` 选择目标目录，并保留各组内的许可、说明及运行配置。

| 分组 | Windows 目标目录 |
|---|---|
| `koumori` | 主程序目录下的 `models\koumori`，保留组内全部 8 个文件 |
| `nemotron3` | 主程序目录下的 `models\nemotron3` |
| `campplus-zh-en` | 当前用户的 `%APPDATA%\AegiNext\models\sherpa-onnx\campplus-zh-en` |
| `sond` | 主程序目录下的 `models\sond`，两份 ONNX 配套更新 |

压缩包内的 `SHA256SUMS.txt` 列出除自身以外的文件摘要。压缩包本身的校验值见 Release 同名附件。

## 来源

- [Koumori 2026.10.25.14](https://github.com/Yohuke-no-Symphony/Aegisub-NEXT-Koumori-Model/releases/tag/2026.10.25.14)，schema 3。内含原运行清单及编码器的 `WHISPER-LICENSE.txt`。
- Nemotron 3 Diarization 离线 ONNX 的 OpenMDW 1.1 许可、来源及导出者说明见 `models/nemotron3`。
- 3D-Speaker CAM++ 的 Apache 2.0 许可、来源及文件名变化见 `models/campplus-zh-en`。
- SOND 和 SV 的 Apache 2.0 许可、来源及 ONNX 导出改动见 `models/sond`。
