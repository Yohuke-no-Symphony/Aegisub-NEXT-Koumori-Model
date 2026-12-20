namespace AegiNext.Koumori.Tools.Core;

/// <summary>Supported offline workflow steps. Model acceptance and installation remain separate.</summary>
public enum WorkflowStage
{
    Status,
    Analyze,
    Prepare,
    Train,
    Context,
    TrainContext,
    Build,
    ExportSegments,
    CheckBaseline,
    Refine,
    PhraseAnalyze,
    PhraseTrain,
    BoundaryAudit,
    BoundaryTrain,
    BoundaryEvaluate,
    RankTrain,
    RankEvaluate,
    VocalTrain,
    VocalEvaluate,
    PairTrain,
    PairEvaluate,
    RepairTrain,
    RepairEvaluate,
    ReleaseTrain,
    ReleaseEvaluate,
    DualTrain,
    DualEvaluate,
    InternalTrain,
    InternalEvaluate
}
