namespace AegiNext.Koumori.Tools.Core;

/// <summary>Durable status of one workflow invocation, with optional fractional progress.</summary>
public sealed record WorkflowJob(
    string Id,
    WorkflowRequest Request,
    JobState State,
    DateTimeOffset StartedAt,
    DateTimeOffset? FinishedAt,
    int? ExitCode,
    string LogPath,
    string Message,
    double? Progress,
    int? ProcessId = null,
    DateTimeOffset? ProcessStartedAt = null);
