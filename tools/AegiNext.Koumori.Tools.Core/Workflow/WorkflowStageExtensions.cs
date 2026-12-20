namespace AegiNext.Koumori.Tools.Core;

/// <summary>Shares experiment controls and trial routing across the command line and desktop.</summary>
public static class WorkflowStageExtensions
{
    /// <summary>Whether this stage trains a model against a frozen baseline.</summary>
    public static bool IsExperimentTraining(this WorkflowStage stage) =>
        stage is WorkflowStage.PhraseTrain or WorkflowStage.BoundaryTrain or WorkflowStage.RankTrain ||
        stage.TrainsFromTrial();

    /// <summary>Whether this stage replays an existing experiment.</summary>
    public static bool IsExperimentEvaluation(this WorkflowStage stage) =>
        stage is WorkflowStage.BoundaryEvaluate or WorkflowStage.RankEvaluate or WorkflowStage.VocalEvaluate
            or WorkflowStage.PairEvaluate or WorkflowStage.RepairEvaluate or WorkflowStage.ReleaseEvaluate
            or WorkflowStage.DualEvaluate or WorkflowStage.InternalEvaluate;

    /// <summary>CPU-first experiments remember their own device independently of the shared training preference.</summary>
    public static WorkflowStage DeviceGroup(this WorkflowStage stage) =>
        stage is WorkflowStage.PairTrain or WorkflowStage.RepairTrain or WorkflowStage.ReleaseTrain
            or WorkflowStage.DualTrain or WorkflowStage.InternalTrain
            ? stage : WorkflowStage.Train;

    /// <summary>Returns the default device for a stage when the caller has not chosen one.</summary>
    public static string DefaultDevice(this WorkflowStage stage) =>
        stage.DeviceGroup() == WorkflowStage.Train ? "auto" : "cpu";

    /// <summary>Returns the displayed name of an experiment family.</summary>
    public static string ExperimentName(this WorkflowStage stage) => stage switch
    {
        WorkflowStage.PhraseTrain => "短句实验",
        WorkflowStage.BoundaryTrain or WorkflowStage.BoundaryEvaluate => "边界实验",
        WorkflowStage.RankTrain or WorkflowStage.RankEvaluate => "候选排序",
        WorkflowStage.VocalTrain or WorkflowStage.VocalEvaluate => "声学起止",
        WorkflowStage.PairTrain or WorkflowStage.PairEvaluate => "成对换气",
        WorkflowStage.RepairTrain or WorkflowStage.RepairEvaluate => "断句修复",
        WorkflowStage.ReleaseTrain or WorkflowStage.ReleaseEvaluate => "收声",
        WorkflowStage.DualTrain or WorkflowStage.DualEvaluate => "双时间",
        WorkflowStage.InternalTrain or WorkflowStage.InternalEvaluate => "句内断句",
        _ => throw new ArgumentOutOfRangeException(nameof(stage))
    };

    /// <summary>Returns the shared title used for an experiment in task lists and forms.</summary>
    public static string ExperimentTitle(this WorkflowStage stage) =>
        stage.ExperimentName() + (stage.IsExperimentEvaluation() ? "评测" : "训练");

    /// <summary>Whether this stage accepts an explicit source trial instead of the latest completed trial.</summary>
    public static bool SupportsTrial(this WorkflowStage stage) =>
        stage.IsExperimentEvaluation() || stage.TrainsFromTrial();

    /// <summary>Identifies the experiment family the optional trial ID refers to.</summary>
    public static string TrialLabel(this WorkflowStage stage) => stage switch
    {
        WorkflowStage.VocalTrain => "排序实验编号",
        WorkflowStage.VocalEvaluate or WorkflowStage.PairTrain => "声学实验编号",
        WorkflowStage.PairEvaluate or WorkflowStage.RepairTrain => "换气实验编号",
        WorkflowStage.RepairEvaluate => "修复实验编号",
        WorkflowStage.ReleaseTrain => "断句修复实验编号",
        WorkflowStage.ReleaseEvaluate or WorkflowStage.DualTrain => "收声实验编号",
        WorkflowStage.DualEvaluate or WorkflowStage.InternalTrain => "双时间实验编号",
        WorkflowStage.InternalEvaluate => "句内断句实验编号",
        _ => "实验编号"
    };

    private static bool TrainsFromTrial(this WorkflowStage stage) =>
        stage is WorkflowStage.VocalTrain or WorkflowStage.PairTrain or WorkflowStage.RepairTrain
            or WorkflowStage.ReleaseTrain or WorkflowStage.DualTrain or WorkflowStage.InternalTrain;
}
