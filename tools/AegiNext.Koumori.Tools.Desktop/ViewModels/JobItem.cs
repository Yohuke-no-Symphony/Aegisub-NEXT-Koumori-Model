using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed record JobItem(WorkflowJob Source)
{
    public bool Running => Source.State == JobState.Running;
    public string Version => string.IsNullOrEmpty(Source.Request.Version) ? "项目" : Source.Request.Version;
    public string Time => Source.StartedAt.ToLocalTime().ToString("MM/dd  HH:mm:ss", System.Globalization.CultureInfo.InvariantCulture);
    public string Status => Source.State switch
    {
        JobState.Succeeded when Source.Request.Stage.IsExperimentTraining()
            || Source.Request.Stage.IsExperimentEvaluation() => "实验完成",
        JobState.Succeeded => "已完成",
        JobState.Failed => "失败",
        JobState.Cancelled => "已取消",
        JobState.Interrupted => "已中断",
        _ => Source.Progress is null ? "运行中" : $"{Source.Progress:P0}"
    };

    public string Name => Source.Request.Stage switch
    {
        WorkflowStage.ExportSegments => "分段导出",
        WorkflowStage.Status => "环境检查",
        WorkflowStage.Analyze => "素材分析",
        WorkflowStage.Prepare => "特征准备",
        WorkflowStage.Train => "基础训练",
        WorkflowStage.Context => "上下文提取",
        WorkflowStage.TrainContext => "上下文训练",
        WorkflowStage.Build => "完整训练",
        WorkflowStage.CheckBaseline => "基准检查",
        WorkflowStage.Refine => "增量训练",
        WorkflowStage.PhraseAnalyze => "困难样本分析",
        WorkflowStage.BoundaryAudit => "边界审计",
        var stage when stage.IsExperimentTraining() || stage.IsExperimentEvaluation() => stage.ExperimentTitle(),
        _ => Source.Request.Stage.ToString()
    };
}
