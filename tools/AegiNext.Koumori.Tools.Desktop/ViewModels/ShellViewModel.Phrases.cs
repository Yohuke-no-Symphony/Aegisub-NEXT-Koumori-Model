using AegiNext.Koumori.Tools.Core;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed partial class ShellViewModel
{
    private PhraseItem[]? phraseItems;
    private int pendingPhrases;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(PhraseAnalyzeLabel))]
    private string? phraseVersion;
    [ObservableProperty]
    private string phraseSearch = "";
    [ObservableProperty]
    private bool phrasePendingOnly = true;
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ReviewModeLabel))]
    private bool blindReview;
    [ObservableProperty]
    private string blindSplit = "验证集";
    [ObservableProperty]
    private bool representativesOnly;
    [ObservableProperty]
    private bool loopPhrase;
    [ObservableProperty]
    private IReadOnlyList<PhraseSource> phraseSources = [];
    [ObservableProperty]
    private PhraseSource? selectedSource;
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(PhraseSummary), nameof(NoPhrases))]
    private IReadOnlyList<PhraseItem> phraseRows = [];
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasPhrase))]
    private PhraseItem? selectedPhrase;
    [ObservableProperty]
    private decimal? phraseStart;
    [ObservableProperty]
    private decimal? phraseEnd;
    [ObservableProperty]
    private decimal? phraseTime;
    [ObservableProperty]
    private decimal? phraseSlot;

    public bool HasPhrase => SelectedPhrase is not null;
    public bool NoPhrases => PhraseRows.Count == 0;
    public string PhraseSummary => phraseItems is null ? "未读取列表"
        : $"待复核 {pendingPhrases}  ·  显示 {PhraseRows.Count} / {phraseItems.Length}";
    public string PhraseAnalyzeLabel => NeedsPhraseContext ? "先提取上下文" : "分析困难样本";
    public string ReviewModeLabel => BlindReview ? "回到复核" : "独立盲标";
    public IReadOnlyList<string> BlindSplits { get; } = ["验证集", "训练集", "全部"];
    private bool NeedsPhraseContext => PhraseVersion is not null &&
        !File.Exists(Path.Combine(Root, "artifacts", "context", PhraseVersion, "corpus.json"));

    partial void OnPhraseVersionChanged(string? value)
    {
        phraseItems = null;
        PhraseSources = [];
        SelectedSource = null;
        pendingPhrases = 0;
        FilterPhrases();
    }

    partial void OnPhraseSearchChanged(string value) => FilterPhrases();
    partial void OnSelectedSourceChanged(PhraseSource? value) => FilterPhrases();
    partial void OnPhrasePendingOnlyChanged(bool value) => FilterPhrases();
    partial void OnRepresentativesOnlyChanged(bool value) => FilterPhrases();
    partial void OnLoopPhraseChanged(bool value) => PlayPhraseCommand.Cancel();
    partial void OnPhraseStartChanged(decimal? value) => PlayPhraseCommand.Cancel();
    partial void OnPhraseEndChanged(decimal? value) => PlayPhraseCommand.Cancel();

    partial void OnBlindReviewChanged(bool value)
    {
        phraseItems = null;
        PhraseSources = [];
        SelectedSource = null;
        pendingPhrases = 0;
        RepresentativesOnly = false;
        PhraseSearch = "";
        BlindSplit = BlindSplits[0];
        FilterPhrases();
    }

    partial void OnBlindSplitChanged(string value) => RefreshSources();

    partial void OnSelectedPhraseChanged(PhraseItem? value)
    {
        PlayPhraseCommand.Cancel();
        PhraseStart = value?.Source.Start;
        PhraseEnd = value?.Source.End;
        PhraseTime = value?.Source.Time;
        PhraseSlot = value?.Source.Slot;
    }

    internal void SetPhrases(PhraseQueue queue)
    {
        if (queue.Version != PhraseVersion || queue.Cases.Any(item => item.Blind != BlindReview))
        {
            return;
        }
        phraseItems = queue.Cases.Select(item => new PhraseItem(item)).ToArray();
        pendingPhrases = queue.Cases.Count(item => item.Decision is null);
        RefreshSources();
    }

    private bool IncludesSplit(PhraseCase row) => !BlindReview || BlindSplit == "全部"
        || row.Split == (BlindSplit == "训练集" ? "train" : "validation");

    private void RefreshSources()
    {
        if (phraseItems is null)
        {
            return;
        }
        var sourceGroup = SelectedSource?.Group;
        PhraseSources = PhraseSource.Collect(phraseItems.Select(item => item.Source).Where(IncludesSplit));
        SelectedSource = PhraseSources.FirstOrDefault(source => source.Group == sourceGroup) ?? PhraseSources[0];
        FilterPhrases();
    }

    private void FilterPhrases()
    {
        var id = SelectedPhrase?.Source.Id;
        var index = id is null ? 0 : PhraseRows.TakeWhile(item => item.Source.Id != id).Count();
        var match = PhraseLabels.Filter(PhraseSearch, PhrasePendingOnly);
        var sourceGroup = SelectedSource?.Group;
        var filtered = phraseItems?.Where(item => IncludesSplit(item.Source)
            && (sourceGroup is null || PhraseSource.Key(item.Source) == sourceGroup)
            && match(item.Source)) ?? [];
        var rows = (RepresentativesOnly
            ? filtered.Where(item => item.Source.Representative).OrderBy(item => item.Source.RepresentativeRank)
            : filtered).ToArray();
        PhraseRows = rows;
        SelectedPhrase = rows.FirstOrDefault(item => item.Source.Id == id)
            ?? (rows.Length == 0 ? null : rows[Math.Min(index, rows.Length - 1)]);
        OnPropertyChanged(nameof(PhraseSummary));
    }

    [RelayCommand]
    private Task AnalyzePhrasesAsync() => StartPhrasesAsync(WorkflowStage.PhraseAnalyze);

    [RelayCommand]
    private Task TrainPhrasesAsync() => StartPhrasesAsync(WorkflowStage.PhraseTrain);

    private Task StartPhrasesAsync(WorkflowStage action)
    {
        if (PhraseVersion is not { } prepared || !Snapshot.Prepared.Contains(prepared))
        {
            ShowMessage("请先在素材分析页准备特征，再选择已准备版本。", true);
            return Task.CompletedTask;
        }
        if (Snapshot.BaselineVersion is null || Snapshot.BaselineVersion != Snapshot.ModelVersion)
        {
            ShowMessage("请先在 data/generation.json 登记与当前安装包一致的基准版本。", true);
            return Task.CompletedTask;
        }
        if (!NeedsPhraseContext)
        {
            return RunAsync(new(action, prepared, Device));
        }
        if (action == WorkflowStage.PhraseTrain)
        {
            ShowMessage("请先提取同版本上下文并分析困难样本。", true);
            return Task.CompletedTask;
        }
        return RunAsync(new(WorkflowStage.Context, prepared, EncoderPackage: EncoderPackage.Trim()), preparingPhrases: true);
    }

    [RelayCommand]
    private Task ToggleBlindAsync()
    {
        BlindReview = !BlindReview;
        return ReadPhrasesAsync();
    }

    [RelayCommand]
    private Task ReadPhrasesAsync()
    {
        if (PhraseVersion is not { } prepared)
        {
            ShowMessage("请先选择已准备版本。", true);
            return Task.CompletedTask;
        }
        return ExecuteAsync("正在读取困难样本…", token => LoadPhrasesAsync(prepared, token));
    }

    private async Task LoadPhrasesAsync(string prepared, CancellationToken token)
    {
        var queue = await phrases.ListAsync(prepared, token, BlindReview);
        SetPhrases(queue);
        ShowMessage($"已读取 {prepared} 的 {queue.Cases.Count} 个样本");
    }

    [RelayCommand]
    private Task ReviewPhraseAsync(string decision)
    {
        if (SelectedPhrase is not { } row || PhraseVersion is not { } prepared)
        {
            return Task.CompletedTask;
        }
        PlayPhraseCommand.Cancel();
        return ExecuteAsync("正在保存复核…", async token =>
        {
            if (PhraseStart is not { } start || PhraseEnd is not { } end || PhraseTime is not { } time
                || PhraseSlot is not { } slot || slot < 0 || slot >= row.Source.Slots || decimal.Truncate(slot) != slot)
            {
                throw new ArgumentException("请填写起止时间、断点和有效的整数声部编号。");
            }
            var change = row.Source.Review(decision, start, end, time, (int)slot);
            SetPhrases(await phrases.ReviewAsync(prepared, change, token, row.Source.Blind));
            ShowMessage($"已保存{PhraseLabels.Decision(decision)}  ·  {row.Source.Project}  {start:0.###} – {end:0.###} 秒");
        });
    }

    [RelayCommand]
    private void UseSuggestion()
    {
        if (SelectedPhrase?.Source.Suggestion(PhraseStart, PhraseEnd) is { } proposal)
        {
            PhraseStart = proposal.Start;
            PhraseEnd = proposal.End;
        }
        else
        {
            ShowMessage("建议端点与当前区间冲突，请核对起止时间。", true);
        }
    }

    [RelayCommand]
    private void NudgePhrase(string command)
    {
        if (SelectedPhrase is not { } row || PhraseStart is not { } from || PhraseEnd is not { } to)
        {
            return;
        }
        var span = row.Source.Nudge(from, to, command);
        PhraseStart = span.Start;
        PhraseEnd = span.End;
    }

    [RelayCommand(IncludeCancelCommand = true)]
    private async Task PlayPhraseAsync(string mode, CancellationToken token)
    {
        if (SelectedPhrase is not { } row || PhraseStart is not { } start || PhraseEnd is not { } end)
        {
            ShowMessage("请先填写试听的起止时间。", true);
            return;
        }
        try
        {
            var source = row.Source;
            var clip = mode switch
            {
                "original" => source.Original(),
                "suggestion" => source.Suggestion() ?? throw new ArgumentException("当前没有可试听的建议。"),
                _ => new PhraseInterval(start, end)
            };
            await PhraseAudio.PlayAsync(source, clip.Start, clip.End, mode == "context", token, LoopPhrase);
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
        }
        catch (Exception exception)
        {
            ShowMessage(exception.Message, true);
        }
    }
}
