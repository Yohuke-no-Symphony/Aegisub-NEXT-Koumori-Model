using AegiNext.Koumori.Tools.Core;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed partial class ShellViewModel
{
    private bool pollingJobs;
    private bool followNewJob;

    public IReadOnlyList<TrainingStage> Stages { get; } =
    [
        new(WorkflowStage.Refine, "基准增量训练", "先核对已安装基准和同源分组。增量训练使用所选版本的特征与上下文，保留原吸附模型。"),
        new(WorkflowStage.Train, "声学从头训练", "使用同版本已准备的特征，检查容量并训练多个种子，导出验证集选出的候选。"),
        new(WorkflowStage.Build, "完整流程从头训练", "依次分析、准备特征、训练基础模型、提取上下文并训练上下文模型。仅导出候选。"),
        new(WorkflowStage.Context, "提取上下文", "基于已准备的特征提取上下文。首次运行可能需要下载编码器。"),
        new(WorkflowStage.TrainContext, "上下文模型", "使用已完成基础训练和上下文提取的版本，另存新的上下文候选。")
    ];
    public IReadOnlyList<string> Devices { get; } = ["auto", "cpu", "mps", "cuda"];

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(BaseOptions), nameof(ContextOptions), nameof(UsesEncoder),
        nameof(NeedsBase), nameof(UsesDevice), nameof(StartLabel), nameof(TrainingInputs), nameof(Refining), nameof(UsesBatchSize))]
    private TrainingStage stage = null!;
    public bool BaseOptions => Stage.Value is WorkflowStage.Train or WorkflowStage.Build;
    public bool ContextOptions => Stage.Value is WorkflowStage.TrainContext or WorkflowStage.Build;
    public bool UsesEncoder => Stage.Value is WorkflowStage.Context or WorkflowStage.Build;
    public bool NeedsBase => Stage.Value == WorkflowStage.TrainContext;
    public IReadOnlyList<string> TrainingInputs => NeedsBase ? Snapshot.ContextBases : Snapshot.Prepared;

    partial void OnStageChanged(TrainingStage value)
    {
        var choices = value.Value == WorkflowStage.TrainContext ? Snapshot.ContextBases : Snapshot.Prepared;
        PreparedVersion = PickVersion(choices, null, PreparedVersion);
    }

    public bool Refining => Stage.Value == WorkflowStage.Refine;
    public bool UsesBatchSize => UsesDevice && !Refining;
    public bool UsesDevice => Stage.Value != WorkflowStage.Context;
    public string StartLabel => Stage.Value switch
    {
        WorkflowStage.Context => "开始提取",
        WorkflowStage.Refine when NeedsRefinementContext => "先提取上下文",
        WorkflowStage.Refine => "开始增量训练",
        WorkflowStage.Build => "启动完整训练",
        _ => "开始训练"
    };

    [ObservableProperty]
    private string version = "";
    private bool NeedsRefinementContext => PreparedVersion is not null &&
        !File.Exists(Path.Combine(Root, "artifacts", "context", PreparedVersion, "corpus.json"));

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(StartLabel))]
    private string? preparedVersion;
    [ObservableProperty]
    private string device = "auto";
    [ObservableProperty]
    private string seeds = "17,29,43";
    [ObservableProperty]
    private int epochs = 80;
    [ObservableProperty]
    private int batchSize = 8;
    [ObservableProperty]
    private int patience = 10;
    [ObservableProperty]
    private int contextEpochs = 12;
    [ObservableProperty]
    private int refinementEpochs = 12;
    [ObservableProperty]
    private string encoderPackage = "";

    [RelayCommand]
    private void UsePrepared()
    {
        if (PreparedVersion is not null)
        {
            Version = NeedsBase ? PreparedVersion + "-context" : PreparedVersion;
        }
    }

    [RelayCommand]
    private Task ExportSampleAsync()
    {
        if (SelectedSample is not { } sample)
        {
            ShowMessage("请先在素材库选择要导出的样本。", true);
            return Task.CompletedTask;
        }
        if (sample.Source.QuarantineReason is { } reason)
        {
            ShowMessage($"此素材已隔离。{reason}", true);
            return Task.CompletedTask;
        }
        var exportVersion = DateTime.Now.ToString("yyyyMMdd-HHmmss-fff", System.Globalization.CultureInfo.InvariantCulture);
        return RunAsync(new(WorkflowStage.ExportSegments, exportVersion, SourceMedia: sample.Source.MediaPath));
    }

    [RelayCommand]
    private Task CheckEnvironmentAsync() => RunAsync(new(WorkflowStage.Status));

    [RelayCommand]
    private Task AnalyzeAsync() => RunAsync(new(WorkflowStage.Analyze, Version.Trim()));

    [RelayCommand]
    private async Task PrepareAsync()
    {
        var target = Report?.Version;
        await RefreshAsync();
        if (HasError)
        {
            return;
        }
        if (!CanPrepare || Report?.Version != target)
        {
            ShowMessage("请先为当前清单运行分析，再准备特征。", true);
            return;
        }
        Version = Report!.Version;
        await RunAsync(new(WorkflowStage.Prepare, Version));
    }

    [RelayCommand]
    private Task CheckBaselineAsync() => RunBaselineAsync(WorkflowStage.CheckBaseline);

    private Task RunBaselineAsync(WorkflowStage action)
    {
        if (Snapshot.BaselineVersion is null || Snapshot.BaselineVersion != Snapshot.ModelVersion)
        {
            ShowMessage("请先在 data/generation.json 登记与当前安装包一致的基准版本。", true);
            return Task.CompletedTask;
        }
        if (PreparedVersion is null || !Snapshot.Prepared.Contains(PreparedVersion))
        {
            ShowMessage("请先为当前样本和隔离清单准备特征。", true);
            return Task.CompletedTask;
        }
        if (action == WorkflowStage.Refine && NeedsRefinementContext)
        {
            return RunAsync(new(WorkflowStage.Context, PreparedVersion, EncoderPackage: EncoderPackage.Trim()));
        }
        return RunAsync(new(action, PreparedVersion, Device, ContextEpochs: RefinementEpochs));
    }

    [RelayCommand]
    private Task TrainAsync()
    {
        if (Refining)
        {
            return RunBaselineAsync(WorkflowStage.Refine);
        }
        var target = Version.Trim();
        if (NeedsBase && (PreparedVersion is null || !Snapshot.ContextBases.Contains(PreparedVersion)))
        {
            ShowMessage("需要同一版本的基础模型、有效特征和已提取的上下文。", true);
            return Task.CompletedTask;
        }
        if (Stage.Value is WorkflowStage.Train or WorkflowStage.Context && !Snapshot.Prepared.Contains(target))
        {
            ShowMessage("所选版本尚未准备特征，请选用已有特征版本或先在素材分析页准备特征。", true);
            return Task.CompletedTask;
        }
        return RunAsync(new(Stage.Value, target, Device, Epochs, BatchSize, Patience,
            Seeds.Trim(), ContextEpochs, NeedsBase ? PreparedVersion : null, EncoderPackage.Trim()));
    }

    private Task RunAsync(WorkflowRequest request)
    {
        return ExecuteAsync("正在启动任务…", async token =>
        {
            followNewJob = true;
            Navigate("jobs");
            var job = await workflow.RunAsync(request, cancellationToken: token);
            followNewJob = false;
            await RefreshJobsAsync(job.Id);
            if (job.State == JobState.Succeeded)
            {
                await LoadWorkspaceAsync(request.Stage == WorkflowStage.Refine
                    ? request.Version + "-generation" : request.Version);
                if (Tasks && (request.Stage is WorkflowStage.Analyze or WorkflowStage.Prepare ||
                              request.Stage == WorkflowStage.Context && Refining))
                {
                    Navigate(request.Stage == WorkflowStage.Analyze ? "analysis" : "training");
                }
            }
            var message = job.State == JobState.Succeeded && request.Stage == WorkflowStage.ExportSegments
                ? $"已导出分段  ·  {Path.Combine(Root, "artifacts", "segments", request.Version)}"
                : job.Message;
            ShowMessage(message, job.State is JobState.Failed or JobState.Interrupted);
        });
    }

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanStart), nameof(HasJobs), nameof(JobSummary), nameof(IsRunning))]
    private IReadOnlyList<JobItem> jobs = [];

    public bool HasJobs => Jobs.Count > 0;
    public bool IsRunning => Jobs.Any(item => item.Running);
    public string JobSummary => Jobs.FirstOrDefault(item => item.Running) is { } current
        ? $"{current.Name} · {current.Status}" : "当前空闲";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasJob), nameof(ShowProgress), nameof(JobProgress), nameof(CanCancel))]
    private JobItem? selectedJob;
    public bool HasJob => SelectedJob is not null;
    public bool CanCancel => SelectedJob?.Running == true;
    public bool ShowProgress => SelectedJob?.Source.Progress is not null;
    public double JobProgress => (SelectedJob?.Source.Progress ?? 0) * 100;

    [ObservableProperty]
    private string logText = "";

    [RelayCommand]
    private void CancelJob()
    {
        try
        {
            if (SelectedJob is { Running: true } job)
            {
                ShowMessage(workflow.Cancel(job.Source.Id) ? "正在请求取消任务…" : "任务已经结束");
            }
        }
        catch (Exception exception)
        {
            ShowMessage(exception.Message, true);
        }
    }

    partial void OnSelectedJobChanged(JobItem? value)
    {
        LogText = "";
        _ = LoadLogAsync(value);
    }

    private async Task LoadLogAsync(JobItem? item)
    {
        if (item is null)
        {
            return;
        }
        try
        {
            var tail = await Task.Run(() => workflow.ReadLog(item.Source.Id));
            if (SelectedJob == item)
            {
                LogText = tail;
            }
        }
        catch (Exception exception)
        {
            if (SelectedJob == item)
            {
                LogText = exception.Message;
            }
        }
    }

    public async Task RefreshJobsAsync(string? id = null)
    {
        if (pollingJobs)
        {
            return;
        }

        pollingJobs = true;
        try
        {
            var next = await Task.Run(() => workflow.ListJobs().Select(item => new JobItem(item)).ToArray());
            if (!next.SequenceEqual(Jobs) || id is not null)
            {
                var selected = followNewJob && next.FirstOrDefault() is { Running: true }
                    ? next[0].Source.Id : id ?? SelectedJob?.Source.Id;
                Jobs = next;
                SelectedJob = next.FirstOrDefault(item => item.Source.Id == selected) ?? next.FirstOrDefault();
                if (SelectedJob?.Running == true)
                {
                    followNewJob = false;
                }
            }
            else if (Tasks && CanCancel)
            {
                await LoadLogAsync(SelectedJob);
            }
        }
        catch (Exception exception)
        {
            ShowMessage(exception.Message, true);
        }
        finally
        {
            pollingJobs = false;
        }
    }
}
