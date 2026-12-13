namespace AegiNext.Koumori.Tools.Core;

/// <summary>One streamed backend or service log line.</summary>
/// <param name="Text">Uninterpreted text suitable for a log view.</param>
/// <param name="IsError">Whether the line originated from stderr or a service error.</param>
public sealed record SampleImportLog(string Text, bool IsError = false);
