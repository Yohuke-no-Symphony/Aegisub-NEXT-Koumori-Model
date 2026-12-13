using AegiNext.Koumori.Tools.Core;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed partial class ShellViewModel
{
    private readonly ISampleImportService importer = new PowerShellSampleImportService();

    public IReadOnlyList<string> DomainChoices { get; } = ["未指定", "对白", "歌曲", "混合"];
    public IReadOnlyList<string> CoverageChoices { get; } = ["选择已校范围", "全片已校", "按区间文件"];

    [ObservableProperty]
    private SampleItem? selectedSample;
    [ObservableProperty]
    private string mediaPath = "";
    [ObservableProperty]
    private string assPath = "";
    [ObservableProperty]
    private string sampleTitle = "";
    [ObservableProperty]
    private string track = "";
    [ObservableProperty]
    private int domainIndex;
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(NeedsRanges))]
    private int coverageIndex;
    [ObservableProperty]
    private string rangesPath = "";
    [ObservableProperty]
    private string profilePath = "";
    [ObservableProperty]
    private bool replaceAss;
    [ObservableProperty]
    private bool useSelectedMedia;
    [ObservableProperty]
    private string importLog = "";

    public bool NeedsRanges => CoverageIndex == (int)CoverageMode.CheckedRanges;

    partial void OnMediaPathChanged(string? oldValue, string newValue)
    {
        if (string.IsNullOrWhiteSpace(SampleTitle) || SampleTitle == Path.GetFileNameWithoutExtension(oldValue))
        {
            SampleTitle = Path.GetFileNameWithoutExtension(newValue);
        }
        Track = "";
        ResetDeclaration();
    }

    partial void OnAssPathChanged(string? oldValue, string newValue)
    {
        ResetDeclaration();
        if (!string.IsNullOrWhiteSpace(oldValue) && !RulesChanged)
        {
            ProfilePath = "";
        }
        InputsChanged();
        if (string.IsNullOrEmpty(newValue))
        {
            ImportLog = "";
        }
    }

    partial void OnProfilePathChanged(string value)
    {
        if (value.Length == 0 && !RulesChanged)
        {
            Template = Templates.FirstOrDefault();
        }
        InputsChanged();
    }

    private void ResetDeclaration()
    {
        CoverageIndex = 0;
        RangesPath = "";
        ReplaceAss = false;
        UseSelectedMedia = false;
    }

    public void PickPair(IEnumerable<string> paths)
    {
        var selection = SampleFileSelection.SelectFiles(paths, MediaPath, AssPath);
        if (selection.ErrorMessage is { } message)
        {
            ShowMessage(message, true);
            return;
        }

        MediaPath = selection.VideoPath ?? "";
        AssPath = selection.AssPath ?? "";
    }

    [RelayCommand]
    private void ReviewSample()
    {
        if (SelectedSample?.Source is not { } sample)
        {
            return;
        }
        OpenSample(sample);
    }

    private void OpenSample(SampleEntry sample)
    {
        MediaPath = sample.MediaPath;
        DomainIndex = Enum.TryParse<SampleDomain>(sample.Domain, true, out var domain) ? (int)domain : 0;
        AssPath = sample.AssPath;
        SampleTitle = sample.Title;
        Track = sample.AudioStreamIndex.ToString();
        ProfilePath = "";
        ResetDeclaration();
        Navigate("import");
    }

    [RelayCommand]
    private Task ImportAsync()
    {
        return ExecuteAsync("正在登记素材…", async token =>
        {
            int? index = null;
            if (!string.IsNullOrWhiteSpace(Track))
            {
                if (!int.TryParse(Track, out var value) || value < 0)
                {
                    throw new ArgumentException("音轨索引请填写非负整数，自动选择时留空。");
                }
                index = value;
            }
            if (RulesChanged)
            {
                throw new InvalidOperationException("模板有未保存的规则，请先保存或放弃这些更改。");
            }

            CancelMatching();
            if (!string.IsNullOrWhiteSpace(AssPath))
            {
                await InspectTemplatesAsync(token);
                if (inspection?.Selection == "ambiguous")
                {
                    throw new InvalidOperationException("没有唯一可靠的匹配，请先手动选择映射模板。");
                }
            }
            var request = new SampleImportRequest(Root, MediaPath.Trim(), AssPath.Trim(), SampleTitle.Trim(),
                (SampleDomain)DomainIndex, (CoverageMode)CoverageIndex, NeedsRanges ? RangesPath.Trim() : null,
                ReplaceAss, AudioStreamIndex: index, MappingProfile: ProfilePath.Trim(), UseSelectedMedia: UseSelectedMedia);
            ImportLog = "";
            var tail = new Queue<string>();
            var progress = new Progress<SampleImportLog>(entry =>
            {
                if (active?.Token != token)
                {
                    return;
                }
                tail.Enqueue(entry.Text);
                if (tail.Count > 10)
                {
                    tail.Dequeue();
                }
                ImportLog = string.Join(Environment.NewLine, tail);
            });
            var result = await importer.ImportAsync(request, progress, token);
            ImportLog = result.Message + Environment.NewLine + result.LogPath;
            if (result.Succeeded)
            {
                ResetDeclaration();
                await LoadWorkspaceAsync();
                NewVersion();
            }
            ShowMessage(result.Message, !result.Succeeded && !result.Cancelled);
        });
    }
}
