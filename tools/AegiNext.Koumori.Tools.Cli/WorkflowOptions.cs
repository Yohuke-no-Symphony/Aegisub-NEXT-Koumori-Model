using System.Globalization;
using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Cli;

internal static class WorkflowOptions
{
    internal static readonly Dictionary<string, WorkflowStage> Stages = new(StringComparer.OrdinalIgnoreCase)
    {
        ["status"] = WorkflowStage.Status,
        ["export"] = WorkflowStage.ExportSegments,
        ["analyze"] = WorkflowStage.Analyze,
        ["prepare"] = WorkflowStage.Prepare,
        ["check-baseline"] = WorkflowStage.CheckBaseline,
        ["refine"] = WorkflowStage.Refine,
        ["phrase-analyze"] = WorkflowStage.PhraseAnalyze,
        ["phrase-train"] = WorkflowStage.PhraseTrain,
        ["boundary-audit"] = WorkflowStage.BoundaryAudit,
        ["boundary-train"] = WorkflowStage.BoundaryTrain,
        ["boundary-evaluate"] = WorkflowStage.BoundaryEvaluate,
        ["rank-train"] = WorkflowStage.RankTrain,
        ["rank-evaluate"] = WorkflowStage.RankEvaluate,
        ["vocal-train"] = WorkflowStage.VocalTrain,
        ["vocal-evaluate"] = WorkflowStage.VocalEvaluate,
        ["pair-train"] = WorkflowStage.PairTrain,
        ["pair-evaluate"] = WorkflowStage.PairEvaluate,
        ["repair-train"] = WorkflowStage.RepairTrain,
        ["repair-evaluate"] = WorkflowStage.RepairEvaluate,
        ["release-train"] = WorkflowStage.ReleaseTrain,
        ["release-evaluate"] = WorkflowStage.ReleaseEvaluate,
        ["dual-train"] = WorkflowStage.DualTrain,
        ["dual-evaluate"] = WorkflowStage.DualEvaluate,
        ["internal-train"] = WorkflowStage.InternalTrain,
        ["internal-evaluate"] = WorkflowStage.InternalEvaluate,
        ["train"] = WorkflowStage.Train,
        ["context"] = WorkflowStage.Context,
        ["train-context"] = WorkflowStage.TrainContext,
        ["build"] = WorkflowStage.Build
    };

    internal static bool Supports(WorkflowStage stage, string option)
    {
        return option switch
        {
            "--source-media" => stage == WorkflowStage.ExportSegments,
            "--previous-context" or "--feedback-manifest" => stage == WorkflowStage.PhraseTrain,
            "--version" => stage != WorkflowStage.Status,
            "--trial" => stage.SupportsTrial(),
            "--device" => stage is WorkflowStage.Train or WorkflowStage.TrainContext or WorkflowStage.Build
                or WorkflowStage.Refine || stage.IsExperimentTraining(),
            "--batch-size" => stage is WorkflowStage.Train or WorkflowStage.TrainContext or WorkflowStage.Build,
            "--epochs" or "--patience" or "--seeds" => stage is WorkflowStage.Train or WorkflowStage.Build,
            "--context-epochs" => stage is WorkflowStage.TrainContext or WorkflowStage.Build or WorkflowStage.Refine,
            "--base-version" => stage == WorkflowStage.TrainContext,
            "--encoder-package" => stage is WorkflowStage.Context or WorkflowStage.Build,
            _ => false
        };
    }

    internal static WorkflowRequest Create(WorkflowStage stage, IReadOnlyDictionary<string, string> values)
    {
        foreach (var key in values.Keys)
        {
            if (!Supports(stage, key))
            {
                throw new ArgumentException($"任务 {stage} 不支持参数 {key}。");
            }
        }
        var defaults = new WorkflowRequest(stage);
        if (values.ContainsKey("--previous-context") != values.ContainsKey("--feedback-manifest"))
        {
            throw new ArgumentException("--previous-context 和 --feedback-manifest 必须同时指定。");
        }
        var version = values.GetValueOrDefault("--version", "");
        var parent = values.GetValueOrDefault("--base-version");
        if (stage != WorkflowStage.Status && string.IsNullOrWhiteSpace(version))
        {
            throw new ArgumentException("请填写版本 --version。");
        }
        if (stage == WorkflowStage.TrainContext && (string.IsNullOrWhiteSpace(parent) || parent == version))
        {
            throw new ArgumentException("上下文训练需要与目标版本不同的基础版本 --base-version。");
        }
        return defaults with
        {
            Version = version,
            BaseVersion = parent,
            SourceMedia = values.GetValueOrDefault("--source-media"),
            PreviousContext = values.GetValueOrDefault("--previous-context"),
            FeedbackManifest = values.GetValueOrDefault("--feedback-manifest"),
            Trial = values.GetValueOrDefault("--trial"),
            EncoderPackage = values.GetValueOrDefault("--encoder-package"),
            Device = values.GetValueOrDefault("--device", defaults.Device),
            Seeds = values.GetValueOrDefault("--seeds", defaults.Seeds),
            Epochs = Number("--epochs", defaults.Epochs),
            BatchSize = Number("--batch-size", defaults.BatchSize),
            Patience = Number("--patience", defaults.Patience),
            ContextEpochs = Number("--context-epochs", defaults.ContextEpochs)
        };

        int Number(string name, int fallback)
        {
            return values.TryGetValue(name, out var value) ? Positive(name, value) : fallback;
        }
    }

    internal static int Positive(string name, string value)
    {
        return int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out var number) && number > 0
            ? number : throw new ArgumentException($"{name} 需要正整数。");
    }
}
