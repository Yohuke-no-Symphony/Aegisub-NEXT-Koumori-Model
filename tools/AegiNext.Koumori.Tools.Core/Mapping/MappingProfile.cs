namespace AegiNext.Koumori.Tools.Core;

/// <summary>Portable, versioned set of ASS labelling rules.</summary>
public sealed record MappingProfile(
    int SchemaVersion,
    string Name,
    IReadOnlyList<MappingRule> Rules);
