namespace Koumori.SampleImport.Core;

/// <summary>Contains an atomic local video/ASS selection or an error that leaves the previous selection intact.</summary>
public sealed record SampleFileSelectionResult(string? VideoPath, string? AssPath, string? ErrorMessage = null);
