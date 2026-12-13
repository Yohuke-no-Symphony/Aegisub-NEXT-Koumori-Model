namespace AegiNext.Koumori.Tools.Core;

/// <summary>Parameters for one operation in the project's PowerShell training workflow.</summary>
public sealed record WorkflowRequest(
    WorkflowStage Stage,
    string Version = "",
    string Device = "auto",
    int Epochs = 80,
    int BatchSize = 8,
    int Patience = 10,
    string Seeds = "17,29,43",
    int ContextEpochs = 12,
    string? BaseVersion = null,
    string? EncoderPackage = null,
    string? SourceMedia = null);
