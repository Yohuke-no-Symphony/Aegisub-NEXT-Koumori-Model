using System.Collections.ObjectModel;
using Koumori.SampleImport.Core;
using Terminal.Gui.App;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace Koumori.SampleImport;

/// <summary>呈现轻量终端表单，拥有一次导入和等待取消完成的退出生命周期。</summary>
public sealed class SampleImportTerminal : IDisposable
{
    private readonly IApplication app;
    private readonly ISampleImportService service;
    private readonly SampleImportForm form;
    private readonly Window window;
    private readonly List<View> inputs = [];
    private readonly TextField project;
    private readonly TextField video;
    private readonly TextField ass;
    private readonly TextField title;
    private readonly TextField ranges;
    private readonly TextField powershell;
    private readonly OptionSelector domain;
    private readonly OptionSelector coverage;
    private readonly CheckBox replace;
    private readonly Button import;
    private readonly Button cancel;
    private readonly Label status;
    private readonly ListView log;
    private CancellationTokenSource? cancellation;
    private Task<SampleImportResult>? operation;
    private Task? observer;
    private BoundedImportProgress? progress;
    private bool running;
    private bool exitRequested;
    private volatile bool shuttingDown;
    private string logText = "";

    /// <summary>创建已初始化应用中的终端窗口；服务可在验证中替换。</summary>
    public SampleImportTerminal(IApplication app, ISampleImportService service, SampleImportForm form)
    {
        this.app = app;
        this.service = service;
        this.form = form;
        window = new() { Title = "Koumori 样本导入 · Tab 切换 / Space 选择 / Esc 退出" };
        window.Add(new Label { Text = "导入仅在点击按钮后执行；未校区间保留为未知。", Width = Dim.Fill(), Height = 1 });
        project = AddPath("项目目录", 1, () => PickProject());
        video = AddPath("视频", 2, () => PickPair("选择视频", [".mp4", ".mkv", ".mov", ".m4v"]));
        ass = AddPath("已校 ASS", 3, () => PickPair("选择已校 ASS", [".ass"]));
        title = AddField("标题目录", 4);
        window.Add(new Label { Text = "领域", X = 0, Y = 5 });
        domain = new()
        {
            X = 12, Y = 5, Width = Dim.Fill(), Height = 1, Orientation = Orientation.Horizontal,
            Labels = ["未分类", "对白", "演唱", "混合"], Value = (int)form.Domain
        };
        window.Add(domain);
        inputs.Add(domain);
        window.Add(new Label { Text = "已校范围", X = 0, Y = 6 });
        coverage = new()
        {
            X = 12, Y = 6, Width = Dim.Fill(), Height = 1, Orientation = Orientation.Horizontal,
            Labels = ["未声明", "全片已校", "指定区间 JSON"], Value = (int)form.Coverage
        };
        window.Add(coverage);
        inputs.Add(coverage);
        ranges = AddPath("区间 JSON", 7, PickRanges);
        replace = new()
        {
            X = 12, Y = 8, Width = Dim.Fill(), Height = 1, Text = "允许修订已有 ASS / 范围 / 领域（旧稿保留）",
            Value = form.ReplaceAss ? CheckState.Checked : CheckState.UnChecked
        };
        window.Add(replace);
        inputs.Add(replace);
        powershell = AddPath("pwsh 可选", 9, PickPowerShell);
        var pair = AddButton("选择配对", 0, 10, () => PickPair("选择一组视频与 ASS", null, true));
        var complete = AddButton("补全配对", 16, 10, CompletePair);
        inputs.AddRange([pair, complete]);
        import = AddButton("导入", 34, 10, StartImport);
        cancel = AddButton("取消", 46, 10, CancelImport);
        cancel.Enabled = false;
        AddButton("退出", 58, 10, RequestExit);
        status = new() { X = 0, Y = 11, Width = Dim.Fill(), Height = 2, Text = "请选择文件并明确已校范围。" };
        window.Add(status);
        var frame = new FrameView { Title = "实时日志与结果（可滚动）", X = 0, Y = 13, Width = Dim.Fill(), Height = Dim.Fill(0, 1) };
        log = new() { Width = Dim.Fill(), Height = Dim.Fill() };
        frame.Add(log);
        window.Add(frame);
        window.Accepting += (_, e) => e.Handled = true;
        window.IsRunningChanging += (_, e) =>
        {
            if (!e.NewValue && running)
            {
                e.Cancel = true;
                RequestExit();
            }
        };
        WriteFields();
    }

    /// <summary>运行终端事件循环，直至用户安全退出。</summary>
    public void Run()
    {
        app.Run(window);
    }

    /// <summary>异常退出时也取消并等待后台进程，随后释放终端视图。</summary>
    public void Dispose()
    {
        shuttingDown = true;
        cancellation?.Cancel();
        operation?.GetAwaiter().GetResult();
        observer?.GetAwaiter().GetResult();
        progress?.Dispose();
        cancellation?.Dispose();
        window.Dispose();
    }

    private TextField AddField(string label, int row, int right = 0)
    {
        window.Add(new Label { Text = label, X = 0, Y = row, Width = 12, Height = 1 });
        var field = new TextField { X = 12, Y = row, Width = Dim.Fill(right), Height = 1 };
        window.Add(field);
        inputs.Add(field);
        return field;
    }

    private TextField AddPath(string label, int row, Action choose)
    {
        var field = AddField(label, row, 12);
        var button = AddButton("选择", Pos.AnchorEnd(10), row, choose);
        button.Width = 10;
        inputs.Add(button);
        return field;
    }

    private Button AddButton(string text, Pos x, int row, Action action)
    {
        var button = new Button { Text = text, X = x, Y = row, IsDefault = false };
        button.Accepting += (_, e) =>
        {
            e.Handled = true;
            action();
        };
        window.Add(button);
        return button;
    }

    private void ReadFields()
    {
        form.ProjectRoot = project.Text;
        form.VideoPath = video.Text;
        form.AssPath = ass.Text;
        form.Title = title.Text;
        form.Domain = (SampleDomain)(domain.Value ?? 0);
        form.Coverage = (CoverageMode)(coverage.Value ?? 0);
        form.CheckedRangesPath = ranges.Text;
        form.ReplaceAss = replace.Value == CheckState.Checked;
        form.PowerShellPath = powershell.Text;
    }

    private void WriteFields()
    {
        project.Text = form.ProjectRoot;
        video.Text = form.VideoPath;
        ass.Text = form.AssPath;
        title.Text = form.Title;
        ranges.Text = form.CheckedRangesPath;
        powershell.Text = form.PowerShellPath;
    }

    private void CompletePair()
    {
        if (running)
        {
            return;
        }
        ReadFields();
        var selected = form.SelectFiles(new[] { form.VideoPath, form.AssPath }.Where(path => !string.IsNullOrWhiteSpace(path)));
        status.Text = selected.ErrorMessage ?? "配对已补全；请确认标题和已校范围后导入。";
        if (selected.ErrorMessage is null)
        {
            WriteFields();
        }
    }

    private void PickProject()
    {
        var paths = Pick("选择 Koumori 项目目录", OpenMode.Directory);
        if (paths.Length > 0)
        {
            project.Text = paths[0];
        }
    }

    private void PickPair(string caption, string[]? extensions, bool multiple = false)
    {
        var paths = Pick(caption, OpenMode.File, extensions, multiple);
        if (paths.Length == 0)
        {
            return;
        }
        ReadFields();
        var selected = form.SelectFiles(paths);
        status.Text = selected.ErrorMessage ?? "已选择样本；覆盖声明仍需明确选择。";
        if (selected.ErrorMessage is null)
        {
            WriteFields();
        }
    }

    private void PickRanges()
    {
        var paths = Pick("选择已校区间 JSON", OpenMode.File, [".json"]);
        if (paths.Length > 0)
        {
            ranges.Text = paths[0];
        }
    }

    private void PickPowerShell()
    {
        var paths = Pick("选择 PowerShell 7（pwsh / pwsh.exe）", OpenMode.File);
        if (paths.Length > 0)
        {
            powershell.Text = paths[0];
        }
    }

    private string[] Pick(string caption, OpenMode mode, string[]? extensions = null, bool multiple = false)
    {
        if (running)
        {
            return [];
        }
        using var picker = new OpenDialog
        {
            Title = caption, OpenMode = mode, AllowsMultipleSelection = multiple, MustExist = true,
            FileOperationsHandler = null!
        };
        if (extensions is not null)
        {
            picker.AllowedTypes.Add(new AllowedType(caption, extensions));
        }
        app.Run(picker);
        return picker.Canceled ? [] : multiple ? picker.FilePaths.ToArray() : [picker.Path];
    }

    private void StartImport()
    {
        if (running || exitRequested)
        {
            return;
        }
        SampleImportRequest request;
        try
        {
            CompletePair();
            ReadFields();
            request = form.CreateRequest();
        }
        catch (Exception error) when (error is ArgumentException or IOException or NotSupportedException)
        {
            status.Text = error.Message;
            return;
        }
        running = true;
        SetBusy(true);
        status.Text = "正在导入… 可取消；退出会先等待进程结束。";
        logText = "";
        log.SetSource(new ObservableCollection<string>());
        progress?.Dispose();
        cancellation?.Dispose();
        cancellation = new();
        progress = new(action =>
        {
            if (!shuttingDown)
            {
                app.Invoke(() =>
                {
                    if (!shuttingDown)
                    {
                        action();
                    }
                });
            }
        }, AppendLog);
        operation = ExecuteAsync(request, progress, cancellation.Token);
        observer = ObserveAsync(operation);
    }

    private async Task<SampleImportResult> ExecuteAsync(SampleImportRequest request,
        IProgress<SampleImportLog> importProgress, CancellationToken token)
    {
        try
        {
            return await service.ImportAsync(request, importProgress, token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
            return new(false, true, null, "Cancelled", "已取消；登记可能已提交，可重新导入确认。");
        }
        catch (Exception error)
        {
            return new(false, false, null, "Failed", error.Message);
        }
    }

    private async Task ObserveAsync(Task<SampleImportResult> current)
    {
        var result = await current.ConfigureAwait(false);
        if (shuttingDown)
        {
            return;
        }
        app.Invoke(() =>
        {
            if (shuttingDown)
            {
                return;
            }
            progress!.Flush();
            progress.Dispose();
            running = false;
            SetBusy(false);
            status.Text = (result.Cancelled ? "已取消：" : result.Succeeded ? "完成：" : "失败：") + result.Message;
            AppendLog(Environment.NewLine + status.Text + Environment.NewLine);
            foreach (var path in new[] { result.VideoPath, result.AssPath, result.LogPath }.OfType<string>())
            {
                AppendLog(path + Environment.NewLine);
            }
            if (exitRequested)
            {
                app.RequestStop(window);
            }
        });
    }

    private void SetBusy(bool busy)
    {
        foreach (var input in inputs)
        {
            input.Enabled = !busy;
        }
        import.Enabled = !busy;
        cancel.Enabled = busy;
    }

    private void CancelImport()
    {
        if (running && cancellation is { IsCancellationRequested: false })
        {
            cancellation.Cancel();
            cancel.Enabled = false;
            status.Text = "正在取消并等待进程退出…";
        }
    }

    private void RequestExit()
    {
        if (running)
        {
            exitRequested = true;
            CancelImport();
        }
        else
        {
            app.RequestStop(window);
        }
    }

    private void AppendLog(string text)
    {
        logText = BoundedImportProgress.Tail(logText + text);
        var lines = new ObservableCollection<string>(logText.Replace("\r\n", "\n").Split('\n'));
        log.SetSource(lines);
        log.Value = lines.Count - 1;
    }
}
