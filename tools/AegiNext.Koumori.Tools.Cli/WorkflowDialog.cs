using System.Collections.ObjectModel;
using AegiNext.Koumori.Tools.Core;
using Terminal.Gui.App;
using Terminal.Gui.Text;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace AegiNext.Koumori.Tools.Cli;

internal static class WorkflowDialog
{
    private const int LABEL_X = 19;
    internal static int FieldLabelWidth { get; } =
        Math.Max(15, WorkflowOptions.Stages.Values.Max(stage => stage.TrialLabel().GetColumns()) + 1);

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
            WorkflowStage.PhraseAnalyze => "困难样本分析",
            WorkflowStage.BoundaryAudit => "边界审计",
            _ when stage.IsExperimentTraining() || stage.IsExperimentEvaluation() => stage.ExperimentTitle(),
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
            WorkflowStage.PhraseAnalyze => "从同版本上下文中筛出可用于训练的困难样本。",
            WorkflowStage.PhraseTrain => "使用复核结果训练短句实验模型，不安装。",
            WorkflowStage.BoundaryAudit => "检查声学标注、边界覆盖和来源隔离。",
            WorkflowStage.BoundaryTrain => "训练边界候选并复验，不安装。",
            WorkflowStage.BoundaryEvaluate => "实验编号留空时评测最近完成的一次实验。",
            WorkflowStage.RankTrain => "训练短句候选排序模型，保留当前安装包。",
            WorkflowStage.RankEvaluate => "实验编号留空时复验最近完成的排序实验。",
            WorkflowStage.VocalTrain => "排序实验编号留空时冻结最近完成的排序实验 R2。",
            WorkflowStage.PairTrain => "声学实验编号留空时使用最近完成的声学起止实验。",
            WorkflowStage.RepairTrain => "换气实验编号留空时使用最近完成的换气实验。",
            WorkflowStage.ReleaseTrain => "断句修复实验编号留空时使用最近完成的断句修复实验。",
            WorkflowStage.DualTrain => "收声实验编号留空时使用最近完成的收声实验。",
            WorkflowStage.InternalTrain => "连续训练三轮。双时间实验编号留空时使用最近完成的实验。",
            _ when stage.IsExperimentEvaluation() => $"{stage.TrialLabel()}留空时复验最近完成的{stage.ExperimentName()}实验。",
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
        var inputX = LABEL_X + FieldLabelWidth;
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
            X = LABEL_X, Y = 11, Width = Dim.Fill(), Height = 1, HotKeySpecifier = new(0xffff), Text = "正在读取登记基准…"
        };
        var description = new Label { X = LABEL_X, Y = 12, Width = Dim.Fill(), Height = 1 };
        var errors = new Label { X = LABEL_X, Y = 13, Width = Dim.Fill(), Height = 2 };
        window.Add(baseline, description, errors);
        var fields = new Dictionary<string, TextField>();
        var versionLabel = Field("--version", "目标版本", defaults.Version);
        string[] deviceNames = ["auto", "cpu", "mps", "cuda"];
        var deviceSelections = new Dictionary<WorkflowStage, int>();
        var devices = new OptionSelector
        {
            X = inputX, Y = 1, Width = Dim.Fill(), Height = 1, Orientation = Orientation.Horizontal,
            Labels = deviceNames, Value = Array.IndexOf(deviceNames, defaults.Device)
        };
        devices.ValueChanged += (_, _) =>
        {
            if (devices.Value is { } index)
            {
                deviceSelections[types[stages.Value ?? 0].DeviceGroup()] = index;
            }
        };
        window.Add(new Label { X = LABEL_X, Y = 1, Text = "设备", Width = FieldLabelWidth, Height = 1 }, devices);
        Field("--epochs", "声学轮数", defaults.Epochs.ToString());
        Field("--batch-size", "批大小", defaults.BatchSize.ToString());
        Field("--patience", "早停轮数", defaults.Patience.ToString());
        Field("--seeds", "随机种子", defaults.Seeds);
        Field("--context-epochs", "上下文轮数", defaults.ContextEpochs.ToString());
        Field("--base-version", "基础版本", "");
        Field("--encoder-package", "编码器目录", "");
        Field("--source-media", "限定媒体", "");
        var trialLabel = Field("--trial", "实验编号", "");
        fields["--version"].TextChanged += (_, _) => fields["--trial"].Text = "";
        stages.ValueChanged += (_, _) => Update();
        stages.Value = Array.IndexOf(types, defaults.Stage);
        Update();
        WorkflowRequest? request = null;
        TerminalViews.AddButton(window, "立即执行", 18, 15, Submit);
        TerminalViews.AddButton(window, "返回", inputX, 15, () => app.RequestStop(window));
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
            var input = new TextField { Text = initial, X = inputX, Y = row, Width = Dim.Fill(), Height = 1 };
            var label = new Label { X = LABEL_X, Y = row, Text = title, Width = FieldLabelWidth, Height = 1 };
            window.Add(label, input);
            fields.Add(name, input);
            return label;
        }

        void Update()
        {
            var stage = types[stages.Value ?? 0];
            fields["--trial"].Text = "";
            trialLabel.Text = stage.TrialLabel();
            var usesBaseline = stage is WorkflowStage.CheckBaseline or WorkflowStage.Refine
                or WorkflowStage.PhraseAnalyze or WorkflowStage.BoundaryAudit
                || stage.IsExperimentTraining() || stage.IsExperimentEvaluation();
            versionLabel.Text = usesBaseline ? "已准备版本" : "目标版本";
            baseline.Visible = usesBaseline;
            if (usesBaseline)
            {
                loading ??= LoadBaselineAsync(token);
            }
            description.Text = Description(stage);
            devices.Value = deviceSelections.GetValueOrDefault(
                stage.DeviceGroup(), Array.IndexOf(deviceNames, stage.DefaultDevice()));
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
                if (devices.Enabled && devices.Value is { } deviceIndex)
                {
                    options.Add("--device", devices.Labels[deviceIndex]);
                }
                request = WorkflowOptions.Create(types[stages.Value ?? 0], options);
                app.RequestStop(window);
            }
            catch (ArgumentException error)
            {
                errors.Text = error.Message;
            }
        }
    }
}
