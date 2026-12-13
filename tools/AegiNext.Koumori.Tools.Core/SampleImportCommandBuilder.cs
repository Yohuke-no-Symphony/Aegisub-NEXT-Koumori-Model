using System.Diagnostics;
using System.Text;

namespace AegiNext.Koumori.Tools.Core;

internal static class SampleImportCommandBuilder
{
    internal static SampleImportRequest Validate(SampleImportRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (string.IsNullOrWhiteSpace(request.ProjectRoot))
        {
            throw new ArgumentException("请选择 Koumori 训练项目目录。");
        }

        var root = Path.GetFullPath(request.ProjectRoot);
        if (!Directory.Exists(root) || !File.Exists(Path.Combine(root, "scripts", "koumori.ps1")) ||
            !File.Exists(Path.Combine(root, "configs", "corpus.json")))
        {
            throw new ArgumentException("项目目录必须包含 scripts/koumori.ps1 和 configs/corpus.json。");
        }

        var video = ExistingFile(request.VideoPath, root, "媒体");
        var ass = ExistingFile(request.AssPath, root, "已校 ASS");
        if (!SampleFileSelection.IsMedia(video))
        {
            throw new ArgumentException($"媒体格式应为 {string.Join("、", SampleFileSelection.MediaExtensions)}。");
        }

        if (request.AudioStreamIndex < 0)
        {
            throw new ArgumentException("音轨索引不能为负数。");
        }

        var profile = string.IsNullOrWhiteSpace(request.MappingProfile)
            ? null
            : ExistingFile(request.MappingProfile, root, "映射模板");

        if (!string.Equals(Path.GetExtension(ass), ".ass", StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException("请选择 .ass 格式的已校字幕。");
        }

        if (string.IsNullOrWhiteSpace(request.Title) || request.Title.Contains('\0'))
        {
            throw new ArgumentException("请填写样本标题。");
        }

        if (!Enum.IsDefined(request.Domain))
        {
            throw new ArgumentException("请选择有效的人声类型。");
        }

        if (!Enum.IsDefined(request.Coverage) || request.Coverage == CoverageMode.Unspecified)
        {
            throw new ArgumentException("请明确选择全片已校，或提供已校区间 JSON。");
        }

        string? ranges = null;
        if (request.Coverage == CoverageMode.FullyChecked && !string.IsNullOrWhiteSpace(request.CheckedRangesPath))
        {
            throw new ArgumentException("全片已校与已校区间 JSON 只能选择一种。");
        }

        if (request.Coverage == CoverageMode.CheckedRanges)
        {
            ranges = ExistingFile(request.CheckedRangesPath, root, "已校区间 JSON");
        }

        return request with { ProjectRoot = root, VideoPath = video, AssPath = ass, CheckedRangesPath = ranges, MappingProfile = profile };
    }

    internal static ProcessStartInfo Build(SampleImportRequest request, string executable, string searchPath)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = executable,
            WorkingDirectory = request.ProjectRoot,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = new UTF8Encoding(false),
            StandardErrorEncoding = new UTF8Encoding(false)
        };
        foreach (var argument in new[]
        {
            "-NoProfile", "-NonInteractive", "-File", Path.Combine(request.ProjectRoot, "scripts", "koumori.ps1"),
            "AddSample", "-Video", request.VideoPath, "-Ass", request.AssPath, "-Title", request.Title,
            "-Domain", request.Domain.ToString().ToLowerInvariant()
        })
        {
            startInfo.ArgumentList.Add(argument);
        }

        if (request.Coverage == CoverageMode.FullyChecked)
        {
            startInfo.ArgumentList.Add("-FullyChecked");
        }
        else
        {
            startInfo.ArgumentList.Add("-CheckedRanges");
            startInfo.ArgumentList.Add(request.CheckedRangesPath!);
        }

        if (request.ReplaceAss)
        {
            startInfo.ArgumentList.Add("-ReplaceAss");
        }

        if (request.AudioStreamIndex is { } index)
        {
            startInfo.ArgumentList.Add("-AudioStreamIndex");
            startInfo.ArgumentList.Add(index.ToString(System.Globalization.CultureInfo.InvariantCulture));
        }

        if (request.MappingProfile is not null)
        {
            startInfo.ArgumentList.Add("-MappingProfile");
            startInfo.ArgumentList.Add(request.MappingProfile);
        }

        if (request.UseSelectedMedia)
        {
            startInfo.ArgumentList.Add("-UseSelectedMedia");
        }

        startInfo.Environment["PATH"] = searchPath;
        startInfo.Environment["PYTHONUTF8"] = "1";
        startInfo.Environment["PYTHONIOENCODING"] = "utf-8";
        startInfo.Environment["PYTHONUNBUFFERED"] = "1";
        startInfo.Environment["NO_COLOR"] = "1";
        return startInfo;
    }

    private static string ExistingFile(string? path, string root, string label)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new ArgumentException($"请选择{label}文件。");
        }

        var fullPath = Path.GetFullPath(path, root);
        if (!File.Exists(fullPath))
        {
            throw new ArgumentException($"{label}文件不存在：{fullPath}");
        }

        return fullPath;
    }
}
