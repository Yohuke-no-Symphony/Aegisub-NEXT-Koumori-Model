using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed record TrainingStage(WorkflowStage Value, string Title, string Description)
{
    internal TrainingStage(WorkflowStage experiment, string description)
        : this(experiment, experiment.ExperimentTitle(), description)
    {
    }
}
