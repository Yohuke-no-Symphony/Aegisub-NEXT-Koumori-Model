using AegiNext.Koumori.Tools.Core;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed partial class ShellViewModel
{
    private Task reportRead = Task.CompletedTask;
    private Task runRead = Task.CompletedTask;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(Samples), nameof(SampleCount), nameof(PartialCount), nameof(ModelVersion),
        nameof(MediaHours), nameof(ReportStatus), nameof(CanPrepare), nameof(TrainingInputs), nameof(StartLabel))]
    private WorkspaceSnapshot snapshot = new([], [], [], [], "");

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(Samples), nameof(Rows))]
    private string search = "";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(Samples), nameof(Rows))]
    private bool issuesOnly;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(Rows), nameof(KnownHours), nameof(ReportStatus), nameof(HasReport),
        nameof(SpeechShare), nameof(SingingShare), nameof(HasCounts), nameof(CanPrepare))]
    private AnalysisReport? report;

    [ObservableProperty]
    private string? analysisVersion;

    [ObservableProperty]
    private string? runVersion;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(Metrics))]
    private RunReport? run;

    public string Metrics => Run is null ? "暂无训练结果" :
        Run.Decision is not null ? DecisionMetrics(Run) :
        Run is { Quality: "passed", Epochs: null, F1: null } ? "模型包已通过验收" :
        Run is { Quality: null, Epochs: null, F1: null } ? "尚无选模或验收记录" :
        $"选模 F1 @ 50 ms    {Run.F1?.ToString("P1", System.Globalization.CultureInfo.CurrentCulture) ?? "—"}       IoU    {Run.IoU?.ToString("P1", System.Globalization.CultureInfo.CurrentCulture) ?? "—"}       " +
        $"种子    {Run.Seed?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "—"}       训练轮数    {Run.Epochs?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "—"}       " +
        $"验收    {Run.Quality switch { "met" or "passed" => "达标", "not_met" => "未达标", null => "未评估", _ => Run.Quality }}";

    private static string DecisionMetrics(RunReport training)
    {
        var summary = training.Decision switch
        {
            "parent_retained" => "保留原模型",
            "validation_improved" => "验证集表现改善",
            _ => training.Decision
        };
        var parts = new List<string> { summary ?? "" };
        if (training.Trials is { } trials)
        {
            parts.Add($"训练试验    {trials} 次");
        }
        if (training.BaselineF1 is { } baseline)
        {
            parts.Add($"基准 F1 @ 50 ms    {baseline:P1}");
        }
        if (training.F1 is { } f1)
        {
            parts.Add($"选模 F1 @ 50 ms    {f1:P1}");
        }
        if (training.Epochs is { } epoch)
        {
            parts.Add($"选中轮次    {epoch}");
        }
        return string.Join("       ", parts);
    }

    public int SampleCount => Snapshot.Samples.Count;
    public int PartialCount => Snapshot.Samples.Count(row => row.Coverage == "partial");
    public string ModelVersion => string.IsNullOrEmpty(Snapshot.ModelVersion) ? "未安装" : Snapshot.ModelVersion;
    public string MediaHours => $"{Snapshot.Samples.Sum(row => row.DurationSeconds) / 3600:N1}";
    public string KnownHours => Report is null ? "—" : $"{Report.KnownSeconds / 3600:N1}";
    public bool HasReport => Report is not null;
    public bool HasCounts => Report is { } result && result.SpeechEvents + result.SingingEvents > 0;
    public double SpeechShare => Report is { } result && HasCounts
        ? 100.0 * result.SpeechEvents / (result.SpeechEvents + result.SingingEvents) : 0;
    public double SingingShare => HasCounts ? 100 - SpeechShare : 0;
    public string ReportStatus => Report switch
    {
        null => "暂无分析报告",
        { Valid: false } => "报告校验未通过",
        { ManifestHash: null } or { ConfigHash: null } => "缺少清单或配置校验信息",
        _ when Snapshot.QuarantineHash != Report.QuarantineHash => "隔离清单已变化，请重新分析",
        _ when Snapshot.ConfigHash != Report.ConfigHash => "分析配置已变化，请新建分析版本",
        _ when Snapshot.ManifestHash != Report.ManifestHash => "素材清单已变化，请新建分析版本",
        _ => "与当前清单一致"
    };

    public bool CanPrepare => Report is { Valid: true, ManifestHash: not null, ConfigHash: not null }
        && Snapshot.ManifestHash == Report.ManifestHash && Snapshot.ConfigHash == Report.ConfigHash
        && Snapshot.QuarantineHash == Report.QuarantineHash;
    public IReadOnlyList<SampleItem> Samples => Snapshot.Samples
        .Where(item => (!IssuesOnly || item.Coverage != "complete" || item.PendingEvents > 0)
            && Matches(item.Title, item.AssPath))
        .Select(item => new SampleItem(item)).ToArray();

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasIssues), nameof(HasSelection))]
    private AnalysisItem? selectedRow;
    public bool HasIssues => SelectedRow?.Source.Pending.Count > 0;
    public bool HasSelection => SelectedRow is not null;

    [RelayCommand]
    private void ReviewRow()
    {
        if (!CanPrepare || SelectedRow is null)
        {
            return;
        }
        var sample = Snapshot.Samples.FirstOrDefault(entry => entry.SourceAss == SelectedRow.Source.AssPath);
        if (sample is null)
        {
            ShowMessage("清单中未找到该条记录，请刷新当前素材库。", true);
            return;
        }
        OpenSample(sample);
    }

    public IReadOnlyList<AnalysisItem> Rows => Report?.Recordings
        .Where(item => (!IssuesOnly || item.Coverage != "complete" || item.PendingEvents > 0 || item.OutsideCoverage > 0)
            && Matches(item.Title, item.AssPath)).Select(item => new AnalysisItem(item)).ToArray() ?? [];

    private bool Matches(string title, string path)
    {
        return string.IsNullOrWhiteSpace(Search) || title.Contains(Search.Trim(), StringComparison.OrdinalIgnoreCase)
            || path.Contains(Search.Trim(), StringComparison.OrdinalIgnoreCase);
    }

    private async Task LoadWorkspaceAsync(string? preferredVersion = null)
    {
        var next = await workspace.ReadAsync();
        var analysis = PickVersion(next.Analyses, preferredVersion, AnalysisVersion);
        var training = PickVersion(next.Runs, preferredVersion, RunVersion ?? next.ModelVersion);
        var prepared = PickVersion(NeedsBase ? next.ContextBases : next.Prepared, preferredVersion, PreparedVersion);
        var phrase = PickVersion(next.Prepared, preferredVersion, PhraseVersion);
        Snapshot = next;
        PhraseVersion = phrase;
        OnPropertyChanged(nameof(PhraseAnalyzeLabel));
        PreparedVersion = prepared;
        if (Version.Length == 0)
        {
            NewVersion();
        }
        if (AnalysisVersion != analysis)
        {
            AnalysisVersion = analysis;
        }
        else
        {
            reportRead = LoadReportAsync(analysis);
        }
        if (RunVersion != training)
        {
            RunVersion = training;
        }
        else
        {
            runRead = LoadRunAsync(training);
        }
        await Task.WhenAll(reportRead, runRead);
    }

    private static string? PickVersion(IReadOnlyList<string> versions, string? preferred, string? previous)
    {
        return versions.FirstOrDefault(item => item == preferred) ?? versions.FirstOrDefault(item => item == previous)
            ?? versions.FirstOrDefault();
    }

    partial void OnAnalysisVersionChanged(string? value)
    {
        reportRead = LoadReportAsync(value);
    }

    private async Task LoadReportAsync(string? selectedVersion)
    {
        if (Report?.Version != selectedVersion)
        {
            Report = null;
        }
        try
        {
            var result = selectedVersion is null ? null : await workspace.ReadAnalysisAsync(selectedVersion);
            if (selectedVersion == AnalysisVersion)
            {
                Report = result;
            }
        }
        catch (Exception exception)
        {
            if (selectedVersion == AnalysisVersion)
            {
                Report = null;
                ShowMessage(exception.Message, true);
            }
        }
    }

    partial void OnRunVersionChanged(string? value)
    {
        runRead = LoadRunAsync(value);
    }

    private async Task LoadRunAsync(string? selectedVersion)
    {
        if (Run?.Version != selectedVersion)
        {
            Run = null;
        }
        try
        {
            var training = selectedVersion is null ? null : await workspace.ReadRunAsync(selectedVersion);
            if (selectedVersion == RunVersion)
            {
                Run = training;
            }
        }
        catch (Exception exception)
        {
            if (selectedVersion == RunVersion)
            {
                Run = null;
                ShowMessage(exception.Message, true);
            }
        }
    }

    [RelayCommand]
    private void NewVersion()
    {
        var prefix = DateTime.Now.ToString("yyyy.MM.dd.", System.Globalization.CultureInfo.InvariantCulture);
        var existing = Snapshot.Analyses.Concat(Snapshot.Prepared).Concat(Snapshot.StalePrepared)
            .Concat(Snapshot.Runs).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var index = 1;
        while (existing.Contains(prefix + index))
        {
            index++;
        }
        Version = prefix + index;
    }
}
