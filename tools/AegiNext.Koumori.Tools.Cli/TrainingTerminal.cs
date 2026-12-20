using System.Collections.ObjectModel;
using AegiNext.Koumori.Tools.Core;
using Terminal.Gui.App;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace AegiNext.Koumori.Tools.Cli;

internal sealed class TrainingTerminal : IDisposable
{
    private readonly IApplication app;
    private readonly string root;
    private readonly WorkflowManager manager;
    private readonly Window window;
    private readonly ListView history = new() { Width = Dim.Fill(), Height = Dim.Fill() };
    private readonly ListView log = new() { Width = Dim.Fill(), Height = Dim.Fill() };
    private readonly Label status = new() { Y = 10, Width = Dim.Fill(), Height = 1 };
    private readonly Label selection = new() { Y = 11, Width = Dim.Fill(), Height = 1 };
    private readonly Button import;
    private readonly Button review;
    private readonly Button submit;
    private readonly Button cancel;
    private IReadOnlyList<WorkflowJob> records = [];
    private CancellationTokenSource? active;
    private Task? operation;
    private Task? refresh;
    private string? logText;
    private string? logId;
    private bool selectNewest;
    private bool closing;
    private bool changingSelection;
    private volatile bool disposed;

    internal TrainingTerminal(IApplication app, string root)
    {
        this.app = app;
        this.root = root;
        manager = new(root);
        var views = new WorkspaceViews(app, root);
        window = new() { Title = "Koumori 训练管理 · Tab 切换 / Enter 选择 / Esc 返回" };
        window.Add(new Label { HotKeySpecifier = new(0xffff), Text = root, Width = Dim.Fill(), Height = 1 });
        TerminalViews.AddButton(window, "样本", 0, 1, views.Samples);
        import = TerminalViews.AddButton(window, "导入", 9, 1, OpenImport);
        TerminalViews.AddButton(window, "分析", 18, 1, views.Analyses);
        TerminalViews.AddButton(window, "结果", 27, 1, views.Runs);
        review = TerminalViews.AddButton(window, "复核", 36, 1, () => PhraseTerminal.Open(app, root));
        submit = TerminalViews.AddButton(window, "新任务", 45, 1, Start);
        cancel = TerminalViews.AddButton(window, "取消任务", 56, 1, Cancel);
        cancel.Enabled = false;
        TerminalViews.AddButton(window, "退出", 69, 1, RequestExit);
        var jobs = new FrameView { Title = "任务记录", Y = 2, Width = Dim.Fill(), Height = 8 };
        var output = new FrameView { Title = "最近 200 行日志", Y = 12, Width = Dim.Fill(), Height = Dim.Fill() };
        jobs.Add(history);
        output.Add(log);
        window.Add(jobs, status, selection, output);
        history.ValueChanged += (_, _) =>
        {
            if (!changingSelection)
            {
                Refresh();
            }
        };
        window.Accepting += (_, e) => e.Handled = true;
        window.IsRunningChanging += (_, e) =>
        {
            if (!e.NewValue && active is not null)
            {
                e.Cancel = true;
                RequestExit();
            }
        };
    }

    private WorkflowJob? Selected => history.Value is { } index && index >= 0 && index < records.Count
        ? records[index] : null;

    internal void Run()
    {
        var timer = app.AddTimeout(TimeSpan.FromSeconds(1), () =>
        {
            Refresh();
            return !disposed;
        });
        try
        {
            Refresh();
            app.Run(window);
        }
        finally
        {
            if (timer is not null)
            {
                app.RemoveTimeout(timer);
            }
        }
    }

    /// <summary>等待本终端启动的工作流停止并释放界面资源。</summary>
    public void Dispose()
    {
        disposed = true;
        active?.Cancel();
        operation?.GetAwaiter().GetResult();
        refresh?.GetAwaiter().GetResult();
        active?.Dispose();
        window.Dispose();
    }

    private void OpenImport()
    {
        using var form = new SampleImportTerminal(app, new PowerShellSampleImportService(),
            new(new() { ProjectRoot = root }));
        form.Run();
    }

    private void Start()
    {
        var request = WorkflowDialog.Configure(app, root, Selected?.Request.Version ?? "");
        if (request is null)
        {
            return;
        }
        active = new();
        review.Enabled = import.Enabled = submit.Enabled = false;
        selectNewest = true;
        status.Text = $"正在启动{WorkflowDialog.Name(request.Stage)}。退出将取消本次任务。";
        operation = ObserveAsync(request, active.Token);
    }

    private async Task ObserveAsync(WorkflowRequest request, CancellationToken token)
    {
        string message;
        try
        {
            var job = await manager.RunAsync(request, cancellationToken: token).ConfigureAwait(false);
            message = job.Message;
        }
        catch (Exception error)
        {
            message = error.Message;
        }
        Dispatch(() =>
        {
            active?.Dispose();
            active = null;
            review.Enabled = import.Enabled = submit.Enabled = true;
            status.Text = message;
            if (closing)
            {
                app.RequestStop(window);
            }
            else
            {
                Refresh();
            }
        });
    }

    private void Refresh()
    {
        if (disposed || refresh is { IsCompleted: false })
        {
            return;
        }
        var id = selectNewest ? null : Selected?.Id;
        refresh = Task.Run(() =>
        {
            try
            {
                var jobs = manager.ListJobs();
                var current = jobs.FirstOrDefault(item => item.Id == id) ?? jobs.FirstOrDefault();
                var text = current is null ? "" : manager.ReadLog(current.Id);
                Dispatch(() =>
                {
                    if (id is not null && id != Selected?.Id)
                    {
                        return;
                    }
                    ApplyJobs(jobs, current, text);
                });
            }
            catch (Exception error)
            {
                Dispatch(() => status.Text = error.Message);
            }
        });
    }

    private void ApplyJobs(IReadOnlyList<WorkflowJob> jobs, WorkflowJob? current, string text)
    {
        if (!records.SequenceEqual(jobs))
        {
            changingSelection = true;
            records = jobs;
            history.SetSource(new ObservableCollection<string>(records.Select(Describe)));
            history.Value = current is null ? null : records.TakeWhile(item => item.Id != current.Id).Count();
            changingSelection = false;
        }
        if (current is not null && (current.Id != logId || active is null))
        {
            selectNewest = false;
        }
        selection.Text = current is null ? "暂无任务。通过“新任务”分析或训练。" : $"{current.Id}  {current.Message}";
        cancel.Enabled = current?.State == JobState.Running;
        if (logId != current?.Id || logText != text)
        {
            var previous = log.Value ?? -1;
            var follow = logId != current?.Id || logText is null || previous >= logText.Count(c => c == '\n');
            logId = current?.Id;
            logText = text;
            var lines = text.Replace("\r\n", "\n").Split('\n');
            log.SetSource(new ObservableCollection<string>(lines));
            log.Value = follow ? lines.Length - 1 : Math.Clamp(previous, 0, lines.Length - 1);
        }
    }

    private static string Describe(WorkflowJob job)
    {
        var state = job.State switch
        {
            JobState.Running => "运行中",
            JobState.Succeeded => "已完成",
            JobState.Failed => "失败",
            JobState.Cancelled => "已取消",
            _ => "已中断"
        };
        var progress = job.Progress is { } value ? $"{value:P0}" : "—";
        return $"{job.StartedAt.ToLocalTime():MM-dd HH:mm:ss}  {state}  {progress}  " +
            $"{WorkflowDialog.Name(job.Request.Stage)}  {job.Request.Version}  {job.Id}";
    }

    private void Cancel()
    {
        if (Selected is not { State: JobState.Running } job)
        {
            return;
        }
        try
        {
            status.Text = manager.Cancel(job.Id) ? "正在等待任务停止。" : "任务已结束或不存在。";
            cancel.Enabled = false;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            status.Text = error.Message;
        }
    }

    private void RequestExit()
    {
        if (active is null)
        {
            app.RequestStop(window);
            return;
        }
        closing = true;
        active.Cancel();
        status.Text = "正在取消本终端启动的任务并等待进程退出。";
    }

    private void Dispatch(Action callback)
    {
        if (!disposed)
        {
            app.Invoke(() =>
            {
                if (!disposed)
                {
                    callback();
                }
            });
        }
    }
}
