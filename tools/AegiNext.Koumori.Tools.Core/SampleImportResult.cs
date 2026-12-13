namespace AegiNext.Koumori.Tools.Core;

/// <summary>Reports a validated backend outcome, cancellation, or a diagnosable failure.</summary>
/// <param name="Succeeded">True only for exit zero and a verified registered, revised or unchanged result.</param>
/// <param name="Cancelled">True when cancellation was requested, even if the backend may have committed.</param>
/// <param name="ExitCode">The actual process exit code, or null when the process was not started.</param>
/// <param name="Status">Registered, Revised, Unchanged, Cancelled, ValidationFailed, DependencyMissing, InvalidOutput or Failed.</param>
/// <param name="Message">User-facing explanation of the outcome.</param>
/// <param name="VideoPath">Absolute registered media path, populated only after verified success.</param>
/// <param name="AssPath">Absolute registered ASS path, populated only after verified success.</param>
/// <param name="LogPath">The project-local UTF-8 log, or null if logging could not be started.</param>
/// <param name="AudioStreamIndex">Registered absolute stream index when returned by the workflow.</param>
/// <param name="PendingEvents">Unresolved labelled rows excluded from supervision.</param>
/// <param name="SupervisedEvents">Vocal events retained after checking coverage and mappings.</param>
public sealed record SampleImportResult(
    bool Succeeded,
    bool Cancelled,
    int? ExitCode,
    string Status,
    string Message,
    string? VideoPath = null,
    string? AssPath = null,
    string? LogPath = null,
    int? AudioStreamIndex = null,
    int PendingEvents = 0,
    int? SupervisedEvents = null);
