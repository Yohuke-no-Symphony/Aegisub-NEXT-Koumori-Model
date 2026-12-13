namespace AegiNext.Koumori.Tools.Core;

/// <summary>One source manifest entry with resolved media and subtitle paths.</summary>
public sealed record SampleEntry(
    string Title,
    string MediaPath,
    string AssPath,
    string Coverage,
    double DurationSeconds,
    int Events,
    int AudioStreamIndex = 0,
    int PendingEvents = 0,
    string? MappingPath = null,
    string? SourceAss = null,
    string? Domain = null,
    string? QuarantineReason = null);
