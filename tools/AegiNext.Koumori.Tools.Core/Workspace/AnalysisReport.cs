namespace AegiNext.Koumori.Tools.Core;

/// <summary>Summary and per-recording findings of one analysis.</summary>
public sealed record AnalysisReport(
    string Version,
    IReadOnlyList<AnalysisRow> Recordings,
    int PairCount,
    int PartialCount,
    int SpeechEvents,
    int SingingEvents,
    int PendingEvents,
    double KnownSeconds,
    bool Valid,
    string? ManifestHash,
    string? ConfigHash,
    string? QuarantineHash = null);
