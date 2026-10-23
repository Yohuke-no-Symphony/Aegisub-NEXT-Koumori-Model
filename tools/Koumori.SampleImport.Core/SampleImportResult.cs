namespace Koumori.SampleImport.Core;

/// <summary>Reports a validated backend outcome, cancellation, or a diagnosable failure.</summary>
/// <param name="Succeeded">True only for exit zero and a verified registered, revised or unchanged result.</param>
/// <param name="Cancelled">True when cancellation was requested, even if the backend may have committed.</param>
/// <param name="ExitCode">The actual process exit code, or null when the process was not started.</param>
/// <param name="Status">Registered, Revised, Unchanged, Cancelled, ValidationFailed, DependencyMissing, InvalidOutput or Failed.</param>
/// <param name="Message">User-facing explanation of the outcome.</param>
/// <param name="VideoPath">Absolute registered video path, populated only after verified success.</param>
/// <param name="AssPath">Absolute registered ASS path, populated only after verified success.</param>
/// <param name="LogPath">The project-local UTF-8 log, or null if logging could not be started.</param>
public sealed record SampleImportResult(
    bool Succeeded,
    bool Cancelled,
    int? ExitCode,
    string Status,
    string Message,
    string? VideoPath = null,
    string? AssPath = null,
    string? LogPath = null);
