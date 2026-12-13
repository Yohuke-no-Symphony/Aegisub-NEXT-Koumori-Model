namespace AegiNext.Koumori.Tools.Core;

/// <summary>Template inventory, selection evidence and resulting label preview from the training parser.</summary>
public sealed record MappingInspection(
    IReadOnlyList<MappingPreviewRow> Rows,
    IReadOnlyList<MappingOption> Profiles,
    string? SelectedPath,
    string Selection,
    IReadOnlyList<string> Warnings);
