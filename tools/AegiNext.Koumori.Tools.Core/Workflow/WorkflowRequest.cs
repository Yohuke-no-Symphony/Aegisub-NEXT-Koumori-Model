namespace AegiNext.Koumori.Tools.Core;

/// <summary>Parameters for one offline training operation.</summary>
public sealed record WorkflowRequest(
    WorkflowStage Stage,
    string Version = "",
    string? Device = null,
    int Epochs = 80,
    int BatchSize = 8,
    int Patience = 10,
    string Seeds = "17,29,43",
    int ContextEpochs = 12,
    string? BaseVersion = null,
    string? EncoderPackage = null,
    string? SourceMedia = null,
    string? PreviousContext = null,
    string? FeedbackManifest = null,
    string? Trial = null)
{
    /// <summary>Resolved device, including explicit auto selection on CPU-default stages.</summary>
    public string Device { get; init; } = Device ?? Stage.DefaultDevice();
}
