using AegiNext.Koumori.Tools.Core;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed partial class ShellViewModel : ObservableObject
{
    private readonly TrainingWorkspace workspace;
    private readonly WorkflowManager workflow;
    private readonly MappingService mappings;
    private readonly PhraseService phrases;
    private CancellationTokenSource? active;
    private Task? refresh;

    public ShellViewModel(string root)
    {
        Root = root;
        workspace = new(root);
        workflow = new(root);
        mappings = new(root);
        phrases = new(root);
        ActivePage = Pages[0];
        Stage = Stages.First(item => item.Value == (File.Exists(Path.Combine(root, "data", "generation.json"))
            ? WorkflowStage.Refine : WorkflowStage.Train));
        Template = Templates[0];
    }

    public string Root { get; }
    public string ProjectName => Path.GetFileName(Path.TrimEndingDirectorySeparator(Root));
    public IReadOnlyList<NavigationPage> Pages { get; } =
    [
        new("overview", "工作区概览", "M3 3H10V10H3Z M14 3H21V10H14Z M3 14H10V21H3Z M14 14H21V21H14Z"),
        new("library", "素材库", "M3 4H7V20H3Z M10 4H13V20H10Z M15 5L18 4L22 19L19 20Z"),
        new("import", "导入素材", "M4 14V20H20V14 M12 3V15 M7 10L12 15L17 10"),
        new("mapping", "映射模板", "M4 5H20 M4 12H20 M4 19H20 M9 2V8 M16 9V15 M8 16V22"),
        new("analysis", "素材分析", "M4 3V21H21 M9 16V11 M14 16V4 M19 16V8"),
        new("phrases", "困难样本", "M3 9V15 M7 4V20 M11 7V17 M15 10V14 M19 5V19 M23 9V15"),
        new("training", "模型训练", "M12 2L22 7L12 12L2 7Z M2 12L12 17L22 12 M2 17L12 22L22 17"),
        new("jobs", "任务与日志", "M4 4H20V20H4Z M8 9L11 12L8 15 M13 15H17")
    ];

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(Overview), nameof(Library), nameof(Importing), nameof(Mapping), nameof(Analysis),
        nameof(Phrases), nameof(Training), nameof(Tasks))]
    private NavigationPage activePage = null!;
    public bool Overview => ActivePage.Key == "overview";
    public bool Library => ActivePage.Key == "library";
    public bool Importing => ActivePage.Key == "import";
    public bool Mapping => ActivePage.Key == "mapping";
    public bool Analysis => ActivePage.Key == "analysis";
    public bool Phrases => ActivePage.Key == "phrases";
    public bool Training => ActivePage.Key == "training";
    public bool Tasks => ActivePage.Key == "jobs";

    [ObservableProperty]
    private string notice = "";

    [ObservableProperty]
    private bool hasError;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanStart))]
    private bool isBusy;

    public bool CanStart => !IsBusy && !Jobs.Any(item => item.Running);

    public void ShowMessage(string text, bool error = false)
    {
        HasError = error;
        Notice = text;
    }

    partial void OnActivePageChanged(NavigationPage value)
    {
        if (value.Key != "phrases")
        {
            PlayPhraseCommand.Cancel();
        }
        Search = "";
        IssuesOnly = false;
        if (value.Key == "jobs")
        {
            _ = RefreshJobsAsync();
        }
    }

    [RelayCommand]
    private void Navigate(string key)
    {
        ActivePage = Pages.First(item => item.Key == key);
    }

    [RelayCommand]
    private Task RefreshAsync()
    {
        if (refresh is not { IsCompleted: false })
        {
            refresh = RefreshWorkspaceAsync();
        }
        return refresh;
    }

    private async Task RefreshWorkspaceAsync()
    {
        try
        {
            if (!IsBusy)
            {
                ShowMessage("工作区已刷新");
            }
            await LoadWorkspaceAsync();
            if (!IsBusy && !RulesChanged && (AssPath.Length == 0 || File.Exists(Path.GetFullPath(AssPath, Root))))
            {
                await RefreshTemplatesAsync();
            }
        }
        catch (Exception exception)
        {
            ShowMessage(exception.Message, true);
        }
        finally
        {
            await RefreshJobsAsync();
        }
    }

    [RelayCommand]
    private void Stop()
    {
        if (active is not null)
        {
            active.Cancel();
            ShowMessage("正在停止当前任务…");
        }
    }

    private async Task ExecuteAsync(string title, Func<CancellationToken, Task> action)
    {
        if (!CanStart)
        {
            ShowMessage("该工作区已有任务运行，可在任务与日志中查看进度。", true);
            return;
        }

        using var cancellation = new CancellationTokenSource();
        active = cancellation;
        IsBusy = true;
        ShowMessage(title);
        try
        {
            await action(cancellation.Token);
        }
        catch (OperationCanceledException)
        {
            ShowMessage("已取消任务");
        }
        catch (Exception exception)
        {
            ShowMessage(exception.Message, true);
        }
        finally
        {
            active = null;
            IsBusy = false;
            await RefreshJobsAsync();
        }
    }
}
