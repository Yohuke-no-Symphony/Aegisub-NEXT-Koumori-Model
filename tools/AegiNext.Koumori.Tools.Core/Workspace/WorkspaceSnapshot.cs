namespace AegiNext.Koumori.Tools.Core;

/// <summary>Registered training pairs and available local workflow outputs.</summary>
public sealed record WorkspaceSnapshot(
    IReadOnlyList<SampleEntry> Samples,
    IReadOnlyList<string> Analyses,
    IReadOnlyList<string> Prepared,
    IReadOnlyList<string> Runs,
    string ModelVersion,
    string? ManifestHash = null,
    string? ConfigHash = null,
    string? QuarantineHash = null)
{
    public string? BaselineVersion { get; init; }
    public IReadOnlyList<string> ContextBases { get; init; } = [];
    public IReadOnlyList<string> StalePrepared { get; init; } = [];
}
