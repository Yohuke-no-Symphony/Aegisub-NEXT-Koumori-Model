using System.Globalization;
using System.Text.RegularExpressions;
using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Cli;

/// <summary>保存一组终端表单草稿，集中处理路径和显式校对声明。</summary>
public sealed class SampleImportForm
{
    private string automaticTitle = "";

    /// <summary>从启动参数预填表单，导入仍须由用户点击按钮。</summary>
    public SampleImportForm(SampleImportArguments arguments)
    {
        ProjectRoot = arguments.ProjectRoot is { } root
            ? ShellPathInput.ResolveSingle(root, Environment.CurrentDirectory)
            : SampleFileSelection.FindProjectRoot() ?? "";
        Domain = arguments.Domain;
        Coverage = arguments.Coverage;
        CheckedRangesPath = arguments.CheckedRangesPath ?? "";
        ReplaceAss = arguments.ReplaceAss;
        PowerShellPath = arguments.PowerShellPath ?? "";
        AudioStreamIndex = arguments.AudioStreamIndex?.ToString(CultureInfo.InvariantCulture) ?? "";
        MappingProfile = arguments.MappingProfile ?? "";
        UseSelectedMedia = arguments.UseSelectedMedia;
        var paths = new[] { arguments.VideoPath, arguments.AssPath }.OfType<string>().Concat(arguments.Files).ToArray();
        if (paths.Length > 0)
        {
            var selection = SelectFiles(paths);
            if (selection.ErrorMessage is { } error)
            {
                throw new ArgumentException(error);
            }
        }
        Title = arguments.Title ?? Title;
    }

    /// <summary>项目根目录。</summary>
    public string ProjectRoot { get; set; }
    /// <summary>视频路径草稿。</summary>
    public string VideoPath { get; set; } = "";
    /// <summary>已校 ASS 路径草稿。</summary>
    public string AssPath { get; set; } = "";
    /// <summary>可编辑的标题目录。</summary>
    public string Title { get; set; } = "";
    /// <summary>领域声明。</summary>
    public SampleDomain Domain { get; set; }
    /// <summary>默认未声明的已校范围。</summary>
    public CoverageMode Coverage { get; set; }
    /// <summary>已校区间 JSON 路径草稿。</summary>
    public string CheckedRangesPath { get; set; }
    /// <summary>显式允许修订旧 ASS 和元数据。</summary>
    public bool ReplaceAss { get; set; }
    /// <summary>可选的 pwsh 路径。</summary>
    public string PowerShellPath { get; set; }

    /// <summary>音频流索引文本，留空表示未指定。</summary>
    public string AudioStreamIndex { get; set; }
    /// <summary>映射模板的 JSON 文件路径。</summary>
    public string MappingProfile { get; set; }
    /// <summary>显式选择以当前媒体为准。</summary>
    public bool UseSelectedMedia { get; set; }

    /// <summary>接受一组明确路径并自动查找同名配对，错误时不改已有字段。</summary>
    public SampleFileSelectionResult SelectFiles(IEnumerable<string> paths)
    {
        try
        {
            var root = string.IsNullOrWhiteSpace(ProjectRoot) ? Environment.CurrentDirectory
                : ShellPathInput.ResolveSingle(ProjectRoot, Environment.CurrentDirectory);
            var candidates = paths.Select(path => ShellPathInput.ResolveSingle(path, root)).ToArray();
            var selection = SampleFileSelection.SelectFiles(candidates, VideoPath, AssPath);
            if (selection.ErrorMessage is not null)
            {
                return selection;
            }
            var previousVideo = VideoPath;
            VideoPath = selection.VideoPath ?? "";
            AssPath = selection.AssPath ?? "";
            if (previousVideo != VideoPath)
            {
                var stem = Path.GetFileNameWithoutExtension(VideoPath);
                var suggested = Regex.IsMatch(stem, "^nano_[0-9a-f]{12}$", RegexOptions.IgnoreCase)
                    ? Path.GetFileName(Path.GetDirectoryName(VideoPath))! : stem;
                if (string.IsNullOrWhiteSpace(Title) || Title == automaticTitle)
                {
                    Title = suggested;
                }
                automaticTitle = suggested;
            }
            return selection;
        }
        catch (Exception error) when (error is ArgumentException or IOException or NotSupportedException)
        {
            return new(VideoPath, AssPath, error.Message);
        }
    }

    /// <summary>在明确提交时生成规范化请求；缺少校对声明不会交给执行服务。</summary>
    public SampleImportRequest CreateRequest()
    {
        if (!Enum.IsDefined(Coverage) || Coverage == CoverageMode.Unspecified)
        {
            throw new ArgumentException("请选择全片已校或提供已校区间 JSON。");
        }
        if (!Enum.IsDefined(Domain))
        {
            throw new ArgumentException("请选择有效的样本领域。");
        }
        if (string.IsNullOrWhiteSpace(Title))
        {
            throw new ArgumentException("请填写样本标题。");
        }
        var root = ShellPathInput.ResolveSingle(ProjectRoot, Environment.CurrentDirectory);
        return new(root, ShellPathInput.ResolveSingle(VideoPath, root), ShellPathInput.ResolveSingle(AssPath, root),
            Title, Domain, Coverage, Coverage == CoverageMode.CheckedRanges ? ShellPathInput.ResolveSingle(CheckedRangesPath, root) : null,
            ReplaceAss, string.IsNullOrWhiteSpace(PowerShellPath) ? null : ShellPathInput.ResolveSingle(PowerShellPath, root),
            string.IsNullOrWhiteSpace(AudioStreamIndex) ? null : SampleImportArguments.ParseStreamIndex(AudioStreamIndex.Trim()),
            string.IsNullOrWhiteSpace(MappingProfile) ? null : ShellPathInput.ResolveSingle(MappingProfile, root),
            UseSelectedMedia);
    }
}
