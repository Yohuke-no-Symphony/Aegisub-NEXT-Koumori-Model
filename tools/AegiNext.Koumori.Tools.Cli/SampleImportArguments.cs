using System.Globalization;
using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Cli;

/// <summary>保存终端表单预填参数；任何参数都不会自动启动导入。</summary>
public sealed record SampleImportArguments
{
    /// <summary>用户指定的项目根目录；留空时向上探测。</summary>
    public string? ProjectRoot { get; init; }
    /// <summary>明确指定的音视频路径。</summary>
    public string? VideoPath { get; init; }
    /// <summary>明确指定的已校 ASS 路径。</summary>
    public string? AssPath { get; init; }
    /// <summary>可编辑的标题预填值。</summary>
    public string? Title { get; init; }
    /// <summary>声明的领域，默认保留样式分类。</summary>
    public SampleDomain Domain { get; init; } = SampleDomain.Unknown;
    /// <summary>明确的已校范围，默认未声明。</summary>
    public CoverageMode Coverage { get; init; } = CoverageMode.Unspecified;
    /// <summary>已校区间 JSON 文件。</summary>
    public string? CheckedRangesPath { get; init; }
    /// <summary>是否明确允许修订已有 ASS 和元数据。</summary>
    public bool ReplaceAss { get; init; }
    /// <summary>可选的 pwsh 可执行文件路径。</summary>
    public string? PowerShellPath { get; init; }
    /// <summary>原媒体的音频流索引，未指定时由导入流程选择。</summary>
    public int? AudioStreamIndex { get; init; }
    /// <summary>已保存的映射模板 JSON 文件。</summary>
    public string? MappingProfile { get; init; }
    /// <summary>显式使用所选媒体。</summary>
    public bool UseSelectedMedia { get; init; }
    /// <summary>仅显示帮助。</summary>
    public bool ShowHelp { get; init; }
    /// <summary>终端启动参数中的媒体或 ASS 位置参数。</summary>
    public IReadOnlyList<string> Files { get; init; } = [];

    /// <summary>解析字面参数，拒绝未知、重复和互斥选项，不运行任何 shell 表达式。</summary>
    public static SampleImportArguments Parse(IReadOnlyList<string> args)
    {
        var options = new SampleImportArguments();
        var supplied = new HashSet<string>(StringComparer.Ordinal);
        var files = new List<string>();
        var positional = false;
        for (var index = 0; index < args.Count; index++)
        {
            var name = args[index];
            if (positional || !name.StartsWith('-'))
            {
                files.Add(name);
                continue;
            }
            if (name == "--")
            {
                positional = true;
                continue;
            }
            if (name == "--media")
            {
                name = "--video";
            }
            if (!supplied.Add(name))
            {
                throw new ArgumentException($"参数不能重复：{name}");
            }
            if (name is "--help" or "-h")
            {
                options = options with { ShowHelp = true };
                continue;
            }
            if (name == "--replace-ass")
            {
                options = options with { ReplaceAss = true };
                continue;
            }
            if (name == "--use-selected-media")
            {
                options = options with { UseSelectedMedia = true };
                continue;
            }
            if (name == "--fully-checked")
            {
                if (options.Coverage != CoverageMode.Unspecified)
                {
                    throw new ArgumentException("--fully-checked 与 --checked-ranges 只能选择一种。");
                }
                options = options with { Coverage = CoverageMode.FullyChecked };
                continue;
            }
            if (name is not ("--project" or "--video" or "--ass" or "--title" or "--domain" or "--checked-ranges"
                or "--powershell" or "--audio-stream-index" or "--mapping-profile"))
            {
                throw new ArgumentException($"未知参数：{name}。使用 --help 查看用法。");
            }
            if (++index >= args.Count || string.IsNullOrWhiteSpace(args[index]) || args[index].StartsWith("--", StringComparison.Ordinal))
            {
                throw new ArgumentException($"{name} 后需要提供值。");
            }
            var value = args[index];
            options = name switch
            {
                "--project" => options with { ProjectRoot = value },
                "--video" => options with { VideoPath = value },
                "--ass" => options with { AssPath = value },
                "--title" => options with { Title = value },
                "--powershell" => options with { PowerShellPath = value },
                "--audio-stream-index" => options with { AudioStreamIndex = ParseStreamIndex(value) },
                "--mapping-profile" => options with { MappingProfile = value },
                "--domain" => options with { Domain = ParseDomain(value) },
                "--checked-ranges" when options.Coverage == CoverageMode.Unspecified => options with
                {
                    Coverage = CoverageMode.CheckedRanges, CheckedRangesPath = value
                },
                _ => throw new ArgumentException("--fully-checked 与 --checked-ranges 只能选择一种。")
            };
        }
        if (files.Count > 2)
        {
            throw new ArgumentException("每次只导入一组媒体与 ASS，位置参数最多两个。");
        }
        return options with { Files = files };
    }

    internal static int ParseStreamIndex(string value)
    {
        return int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out var index)
            ? index : throw new ArgumentException("音频流索引应为非负整数。");
    }

    private static SampleDomain ParseDomain(string value)
    {
        return value.ToLowerInvariant() switch
        {
            "unknown" => SampleDomain.Unknown,
            "speech" => SampleDomain.Speech,
            "singing" => SampleDomain.Singing,
            "mixed" => SampleDomain.Mixed,
            _ => throw new ArgumentException("--domain 必须为 unknown、speech、singing 或 mixed。")
        };
    }
}
