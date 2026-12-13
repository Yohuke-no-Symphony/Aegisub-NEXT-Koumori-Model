using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace AegiNext.Koumori.Tools.Core;

internal static class WorkflowCommand
{
    internal static WorkflowRequest Validate(string root, WorkflowRequest request)
    {
        if (!Enum.IsDefined(request.Stage))
        {
            throw new ArgumentException("未知的工作流阶段。");
        }
        if (request.Stage != WorkflowStage.Status || !string.IsNullOrEmpty(request.Version))
        {
            ValidateVersion(request.Version);
        }
        if (request.Stage is WorkflowStage.Build or WorkflowStage.Refine)
        {
            ValidateVersion(request.Version + (request.Stage == WorkflowStage.Build ? "-context" : "-generation"));
        }
        if (request.Stage == WorkflowStage.Refine && request.ContextEpochs > 12)
        {
            throw new ArgumentException("基准增量训练每组最多 12 轮。");
        }
        if (request.Stage == WorkflowStage.TrainContext)
        {
            ValidateVersion(request.BaseVersion);
            if (string.Equals(request.Version, request.BaseVersion, StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException("上下文训练需要与基础版本不同的新版本号。");
            }
        }
        if (request.Device is not ("auto" or "cpu" or "mps" or "cuda"))
        {
            throw new ArgumentException("训练设备必须为 auto、cpu、mps 或 cuda。");
        }
        if (request.Epochs is < 1 or > 10000 || request.Patience is < 1 or > 10000 ||
            request.ContextEpochs is < 1 or > 10000 || request.BatchSize is < 1 or > 1024)
        {
            throw new ArgumentException("轮数与早停耐心值应在 1 至 10000 之间，批大小应在 1 至 1024 之间。");
        }
        ArgumentException.ThrowIfNullOrWhiteSpace(request.Seeds);
        var seeds = new HashSet<uint>();
        foreach (var value in request.Seeds.Split(','))
        {
            if (!value.All(char.IsAsciiDigit) ||
                !uint.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out var seed) ||
                !seeds.Add(seed))
            {
                throw new ArgumentException("请使用逗号分隔的、不重复的 32 位非负整数种子。");
            }
        }
        var encoder = request.EncoderPackage;
        if (!string.IsNullOrWhiteSpace(encoder) && request.Stage is WorkflowStage.Context or WorkflowStage.Build)
        {
            encoder = Path.GetFullPath(encoder, root);
            if (!Directory.Exists(encoder))
            {
                throw new ArgumentException("指定的编码器目录不存在。");
            }
        }
        else
        {
            encoder = null;
        }
        return request with { EncoderPackage = encoder };
    }

    internal static void ValidateVersion(string? version)
    {
        if (string.IsNullOrWhiteSpace(version) ||
            !Regex.IsMatch(version, @"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\z", RegexOptions.CultureInvariant))
        {
            throw new ArgumentException("版本号应为 1 至 64 个字符，首位为字母或数字，可包含点、下划线和短横线。");
        }
    }

    internal static ProcessStartInfo Build(string root, WorkflowRequest request)
    {
        var searchPath = SampleImportEnvironment.SearchPath();
        var executable = SampleImportEnvironment.FindPowerShell(searchPath);
        var info = new ProcessStartInfo
        {
            FileName = executable ?? throw new FileNotFoundException("未找到 PowerShell 7（pwsh）。"),
            WorkingDirectory = root,
            CreateNoWindow = true,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
            ArgumentList =
            {
                "-NoProfile", "-NonInteractive", "-File", Path.Combine(root, "scripts", "koumori.ps1"),
                request.Stage.ToString()
            }
        };
        void Add(string parameter, string value)
        {
            info.ArgumentList.Add(parameter);
            info.ArgumentList.Add(value);
        }

        if (request.Stage != WorkflowStage.Status)
        {
            Add("-Version", request.Version);
        }
        if (request.Stage is WorkflowStage.Build or WorkflowStage.Train or WorkflowStage.TrainContext)
        {
            Add("-Device", request.Device);
            Add("-BatchSize", request.BatchSize.ToString(CultureInfo.InvariantCulture));
        }
        if (request.Stage is WorkflowStage.Build or WorkflowStage.Train)
        {
            Add("-Seeds", request.Seeds);
            Add("-Epochs", request.Epochs.ToString(CultureInfo.InvariantCulture));
            Add("-Patience", request.Patience.ToString(CultureInfo.InvariantCulture));
        }
        if (request.Stage == WorkflowStage.Refine)
        {
            Add("-Device", request.Device);
        }
        if (request.Stage is WorkflowStage.Build or WorkflowStage.TrainContext or WorkflowStage.Refine)
        {
            Add("-ContextEpochs", request.ContextEpochs.ToString(CultureInfo.InvariantCulture));
        }
        if (request.Stage == WorkflowStage.TrainContext)
        {
            Add("-BaseVersion", request.BaseVersion!);
        }
        if (request.Stage == WorkflowStage.ExportSegments && !string.IsNullOrWhiteSpace(request.SourceMedia))
        {
            Add("-SourceMedia", request.SourceMedia);
        }
        if (request.EncoderPackage is not null)
        {
            Add("-EncoderPackage", request.EncoderPackage);
        }
        info.Environment["PATH"] = searchPath;
        info.Environment["PYTHONUTF8"] = "1";
        info.Environment["PYTHONIOENCODING"] = "utf-8";
        info.Environment["PYTHONUNBUFFERED"] = "1";
        info.Environment["KOUMORI_TOOLS_PROGRESS"] = "1";
        info.Environment["NO_COLOR"] = "1";
        return info;
    }
}
