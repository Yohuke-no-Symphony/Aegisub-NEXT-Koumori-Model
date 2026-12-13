namespace AegiNext.Koumori.Tools.Core;

/// <summary>A combination observed in the ASS file and its proposed or resolved labels.</summary>
public sealed record MappingPreviewRow(
    string Style,
    string Actor,
    string Effect,
    int Count,
    string Example,
    string Status,
    MappingRule Suggestion,
    int UnpairedTranslations = 0);
