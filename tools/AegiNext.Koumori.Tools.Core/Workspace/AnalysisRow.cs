namespace AegiNext.Koumori.Tools.Core;

/// <summary>Diagnostics for a recording in an immutable analysis report.</summary>
public sealed record AnalysisRow(
    string Title,
    string Coverage,
    int Events,
    int ExcludedEvents,
    int OutsideCoverage,
    int PendingEvents,
    int OverlapEvents,
    string AssPath,
    bool HasOverlapCounts,
    IReadOnlyList<ReviewIssue> Pending);
