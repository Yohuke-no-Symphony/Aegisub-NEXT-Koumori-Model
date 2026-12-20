using System.Diagnostics;
using System.Globalization;

namespace AegiNext.Koumori.Tools.Core;

/// <summary>Plays the selected source WAV in place without creating preview files.</summary>
public static class PhraseAudio
{
    /// <summary>Plays an interval or repeats it until cancelled, optionally adding one second of context on each side.</summary>
    public static async Task PlayAsync(PhraseCase source, decimal start, decimal end, bool withContext,
        CancellationToken cancellationToken, bool loop = false)
    {
        var clip = source.Playback(start, end, withContext);
        var path = source.AudioPath;
        if (!Path.IsPathFullyQualified(path) || !Path.GetExtension(path).Equals(".wav", StringComparison.OrdinalIgnoreCase)
            || !File.Exists(path))
        {
            throw new FileNotFoundException($"找不到原始 WAV 音频 {path}。", path);
        }
        var search = SampleImportEnvironment.SearchPath();
        var info = new ProcessStartInfo
        {
            FileName = SampleImportEnvironment.FindOnPath("ffplay", search)
                ?? throw new FileNotFoundException("试听需要 ffplay，请安装包含 ffplay 的 FFmpeg 并加入 PATH。"),
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        info.Environment["PATH"] = search;
        foreach (var argument in new[] { "-v", "error", "-nodisp", "-autoexit", "-nostats",
                     "-ss", clip.Start.ToString(CultureInfo.InvariantCulture),
                     "-t", (clip.End - clip.Start).ToString(CultureInfo.InvariantCulture), "-i", path })
        {
            info.ArgumentList.Add(argument);
        }
        do
        {
            await ProjectProcess.RunAsync(info, cancellationToken).ConfigureAwait(false);
        } while (loop && !cancellationToken.IsCancellationRequested);
    }
}
