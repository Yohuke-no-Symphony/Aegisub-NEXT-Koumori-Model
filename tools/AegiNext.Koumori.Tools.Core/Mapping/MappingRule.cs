namespace AegiNext.Koumori.Tools.Core;

/// <summary>Maps a selector to supervised labels. Null actor or effect means any value.</summary>
public sealed record MappingRule(
    string Style,
    string? Actor,
    string? Effect,
    string Role,
    string Domain,
    string Language,
    string Usage,
    [property: System.Text.Json.Serialization.JsonRequired] bool Group);
