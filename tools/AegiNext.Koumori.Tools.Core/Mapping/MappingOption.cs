namespace AegiNext.Koumori.Tools.Core;

/// <summary>A project template or frozen registration with its matching ASS line count.</summary>
public sealed record MappingOption(string Name, string Path, string Source, int Matched, int Total);
