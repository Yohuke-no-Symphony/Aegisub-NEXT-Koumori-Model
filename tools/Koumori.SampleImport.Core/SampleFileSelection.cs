using System.Text;

namespace Koumori.SampleImport.Core;

/// <summary>Resolves local file selections and the training checkout without modifying source files.</summary>
public static class SampleFileSelection
{
    private static readonly HashSet<string> videoExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".mp4", ".mkv", ".mov", ".m4v"
    };

    /// <summary>Accepts one video and one ASS in either order and finds a unique same-directory companion for single-file input.</summary>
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
                return new(currentVideoPath, currentAssPath, "请选择本机存在的视频和 ASS 文件，不能拖入目录。 ");
            }
            if (files.Any(path => !IsVideo(path) && !IsAss(path)))
            {
                return new(currentVideoPath, currentAssPath, "支持 MP4、MKV、MOV、M4V 和 ASS；已校范围请用 JSON 选择按钮。 ");
            }
            var videos = files.Where(IsVideo).ToArray();
            var subtitles = files.Where(IsAss).ToArray();
            if (videos.Length > 1 || subtitles.Length > 1)
            {
                return new(currentVideoPath, currentAssPath, "每次导入一组视频和 ASS，请分别选择要对应的文件。 ");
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
                var matches = FindCompanions(subtitles[0], IsVideo);
                if (matches.Length > 1)
                {
                    return new(currentVideoPath, currentAssPath, "找到多个同名视频，请同时拖入视频与 ASS 明确配对。 ");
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

    private static bool IsVideo(string path) => videoExtensions.Contains(Path.GetExtension(path));
    private static bool IsAss(string path) => string.Equals(Path.GetExtension(path), ".ass", StringComparison.OrdinalIgnoreCase);
}
