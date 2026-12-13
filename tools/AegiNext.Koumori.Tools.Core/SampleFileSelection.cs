using System.Text;

namespace AegiNext.Koumori.Tools.Core;

/// <summary>Resolves local file selections and the training checkout without modifying source files.</summary>
public static class SampleFileSelection
{
    /// <summary>Supported audio and video file suffixes.</summary>
    public static IReadOnlyList<string> MediaExtensions { get; } =
        Array.AsReadOnly(new[] { ".mp4", ".mkv", ".mov", ".m4v", ".mp3", ".m4a", ".wav", ".flac" });

    /// <summary>Accepts one media file and one ASS in either order and finds a unique same-directory companion for single-file input.</summary>
    public static SampleFileSelectionResult SelectFiles(IEnumerable<string> paths, string? currentVideoPath = null,
        string? currentAssPath = null)
    {
        ArgumentNullException.ThrowIfNull(paths);
        try
        {
            var comparer = OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal;
            var files = paths.Select(Path.GetFullPath).Distinct(comparer).ToArray();
            if (files.Length == 0)
            {
                return new(currentVideoPath, currentAssPath);
            }
            if (files.Any(path => !File.Exists(path)))
            {
                return new(currentVideoPath, currentAssPath, "请选择本机存在的媒体和 ASS 文件，不能拖入目录。 ");
            }
            if (files.Any(path => !IsMedia(path) && !IsAss(path)))
            {
                return new(currentVideoPath, currentAssPath, "请选择受支持的音频、视频或 ASS 文件。");
            }
            var videos = files.Where(IsMedia).ToArray();
            var subtitles = files.Where(IsAss).ToArray();
            if (videos.Length > 1 || subtitles.Length > 1)
            {
                return new(currentVideoPath, currentAssPath, "每次导入一组媒体和 ASS，请分别选择要对应的文件。 ");
            }
            var video = videos.FirstOrDefault() ?? currentVideoPath;
            var ass = subtitles.FirstOrDefault() ?? currentAssPath;
            if (videos.Length == 1 && subtitles.Length == 0)
            {
                var matches = FindCompanions(videos[0], IsAss);
                if (matches.Length > 1)
                {
                    return new(currentVideoPath, currentAssPath, "找到多份同名 ASS，请使用选择按钮明确指定。 ");
                }
                ass = matches.FirstOrDefault() ?? currentAssPath;
            }
            else if (subtitles.Length == 1 && videos.Length == 0)
            {
                var matches = FindCompanions(subtitles[0], IsMedia);
                if (matches.Length > 1)
                {
                    return new(currentVideoPath, currentAssPath, "找到多个同名媒体，请同时拖入媒体与 ASS 明确配对。 ");
                }
                video = matches.FirstOrDefault() ?? currentVideoPath;
            }
            return new(video, ass);
        }
        catch (Exception exception) when (exception is ArgumentException or IOException or UnauthorizedAccessException or NotSupportedException)
        {
            return new(currentVideoPath, currentAssPath, "无法读取所选文件：" + exception.Message);
        }
    }

    /// <summary>Finds an ancestor containing scripts/koumori.ps1 and configs/corpus.json, starting at a directory or file.</summary>
    public static string? FindProjectRoot(string? startingDirectory = null)
    {
        if (startingDirectory is null)
        {
            return FindProjectRoot(Environment.CurrentDirectory) ?? FindProjectRoot(AppContext.BaseDirectory);
        }
        try
        {
            var path = Path.GetFullPath(startingDirectory);
            var directory = File.Exists(path) ? new FileInfo(path).Directory : Directory.Exists(path) ? new DirectoryInfo(path) : null;
            while (directory is not null)
            {
                if (File.Exists(Path.Combine(directory.FullName, "scripts", "koumori.ps1"))
                    && File.Exists(Path.Combine(directory.FullName, "configs", "corpus.json")))
                {
                    return directory.FullName;
                }
                directory = directory.Parent;
            }
            return null;
        }
        catch (Exception exception) when (exception is ArgumentException or IOException or UnauthorizedAccessException or NotSupportedException)
        {
            return null;
        }
    }

    private static string[] FindCompanions(string path, Func<string, bool> accepts)
    {
        var stem = Path.GetFileNameWithoutExtension(path).Normalize(NormalizationForm.FormC);
        return Directory.EnumerateFiles(Path.GetDirectoryName(path)!)
            .Where(candidate => accepts(candidate) && string.Equals(
                Path.GetFileNameWithoutExtension(candidate).Normalize(NormalizationForm.FormC), stem, StringComparison.OrdinalIgnoreCase))
            .ToArray();
    }

    /// <summary>Checks a path against the same suffixes as the import service.</summary>
    public static bool IsMedia(string path) => MediaExtensions.Contains(Path.GetExtension(path), StringComparer.OrdinalIgnoreCase);
    private static bool IsAss(string path) => string.Equals(Path.GetExtension(path), ".ass", StringComparison.OrdinalIgnoreCase);
}
