using System.Collections.ObjectModel;
using AegiNext.Koumori.Tools.Core;
using Terminal.Gui.App;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace AegiNext.Koumori.Tools.Cli;

internal static class WorkflowDialog
{
    internal static string Name(WorkflowStage stage)
    {
        return stage switch
        {
            WorkflowStage.Status => "检查环境",
            WorkflowStage.ExportSegments => "导出分段",
            WorkflowStage.Analyze => "分析样本",
            WorkflowStage.Prepare => "准备特征",
            WorkflowStage.CheckBaseline => "基准审计",
            WorkflowStage.Refine => "基准增量训练",
            WorkflowStage.Train => "声学从头训练",
            WorkflowStage.Context => "上下文特征",
            WorkflowStage.TrainContext => "上下文训练",
            WorkflowStage.Build => "全流程从头训练",
            _ => throw new ArgumentOutOfRangeException(nameof(stage))
        };
    }

    internal static string Description(WorkflowStage stage)
    {
        return stage switch
        {
            WorkflowStage.CheckBaseline => "仅审计基准和样本，不训练。",
            WorkflowStage.Refine => "复用同版本上下文，输出 <版本>-generation，不安装。",
            WorkflowStage.Train => "从头训练声学模型。",
            WorkflowStage.Build => "从头执行全流程训练。",
            _ => ""
        };
    }

    internal static WorkflowRequest? Configure(IApplication app, string root, string version)
    {
        using var window = new Window();
        window.Title = "新建任务";
        return Show(app, root, version, window);
    }

    private static WorkflowRequest? Show(IApplication app, string root, string version, Window window)
    {
        using var cancellation = new CancellationTokenSource();
        var token = cancellation.Token;
        Task? loading = null;
        var types = WorkflowOptions.Stages.Values.ToArray();
        var stages = new ListView { Width = 18, Height = Dim.Fill(3) };
        stages.SetSource(new ObservableCollection<string>(types.Select(Name)));
        window.Add(stages);
        var defaults = new WorkflowRequest(WorkflowStage.Analyze, version);
        var baseline = new Label
        {
            X = 19, Y = 10, Width = Dim.Fill(), Height = 1, HotKeySpecifier = new(0xffff), Text = "正在读取登记基准…"
        };
        var description = new Label { X = 19, Y = 11, Width = Dim.Fill(), Height = 1 };
        var errors = new Label { X = 19, Y = 12, Width = Dim.Fill(), Height = 2 };
        window.Add(baseline, description, errors);
        var fields = new Dictionary<string, TextField>();
        var versionLabel = Field("--version", "目标版本", defaults.Version);
        var devices = new OptionSelector
        {
            X = 34, Y = 1, Width = Dim.Fill(), Height = 1, Orientation = Orientation.Horizontal,
            Labels = ["auto", "cpu", "mps", "cuda"], Value = 0
        };
        window.Add(new Label { X = 19, Y = 1, Text = "设备", Width = 15, Height = 1 }, devices);
        Field("--epochs", "声学轮数", defaults.Epochs.ToString());
        Field("--batch-size", "批大小", defaults.BatchSize.ToString());
        Field("--patience", "早停轮数", defaults.Patience.ToString());
        Field("--seeds", "随机种子", defaults.Seeds);
        Field("--context-epochs", "上下文轮数", defaults.ContextEpochs.ToString());
        Field("--base-version", "基础版本", "");
        Field("--encoder-package", "编码器目录", "");
        Field("--source-media", "限定媒体", "");
        var stage = defaults.Stage;
        stages.ValueChanged += (_, _) => Update();
        stages.Value = Array.IndexOf(types, stage);
        Update();
        WorkflowRequest? request = null;
        TerminalViews.AddButton(window, "立即执行", 18, 14, Submit);
        TerminalViews.AddButton(window, "返回", 34, 14, () => app.RequestStop(window));
        window.Accepting += (_, e) => e.Handled = true;
        try
        {
            app.Run(window);
            return request;
        }
        finally
        {
            cancellation.Cancel();
            loading?.GetAwaiter().GetResult();
        }

        Label Field(string name, string title, string initial)
        {
            var row = fields.Count == 0 ? 0 : fields.Count + 1;
            var input = new TextField { Text = initial, X = 34, Y = row, Width = Dim.Fill(), Height = 1 };
            var label = new Label { X = 19, Y = row, Text = title, Width = 15, Height = 1 };
            window.Add(label, input);
            fields.Add(name, input);
            return label;
        }

        void Update()
        {
            stage = types[stages.Value ?? 0];
            var usesBaseline = stage is WorkflowStage.CheckBaseline or WorkflowStage.Refine;
            versionLabel.Text = usesBaseline ? "已准备版本" : "目标版本";
            baseline.Visible = usesBaseline;
            if (usesBaseline)
            {
                loading ??= LoadBaselineAsync(token);
            }
            description.Text = Description(stage);
            devices.Enabled = WorkflowOptions.Supports(stage, "--device");
            foreach (var (name, field) in fields)
            {
                field.Enabled = WorkflowOptions.Supports(stage, name);
            }
            errors.Text = "";
        }

        async Task LoadBaselineAsync(CancellationToken requestToken)
        {
            string message;
            try
            {
                var snapshot = await new TrainingWorkspace(root).ReadAsync(requestToken).ConfigureAwait(false);
                message = string.IsNullOrWhiteSpace(snapshot.BaselineVersion)
                    ? "data/generation.json 尚未登记基准。"
                    : $"登记基准  {snapshot.BaselineVersion}";
            }
            catch (OperationCanceledException) when (requestToken.IsCancellationRequested)
            {
                return;
            }
            catch (Exception error)
            {
                message = error.Message;
            }
            app.Invoke(() =>
            {
                if (!requestToken.IsCancellationRequested)
                {
                    baseline.Text = message;
                }
            });
        }

        void Submit()
        {
            try
            {
                var options = fields.Where(pair => pair.Value.Enabled && !string.IsNullOrWhiteSpace(pair.Value.Text))
                    .ToDictionary(pair => pair.Key, pair => pair.Value.Text.Trim());
                if (devices.Enabled)
                {
                    options.Add("--device", devices.Labels[devices.Value ?? 0]);
                }
                request = WorkflowOptions.Create(stage, options);
                app.RequestStop(window);
            }
            catch (ArgumentException error)
            {
                errors.Text = error.Message;
            }
        }
    }
}
