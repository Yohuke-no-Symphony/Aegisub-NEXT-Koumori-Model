namespace AegiNext.Koumori.Tools.Core;

/// <summary>Lifecycle of one project-local workflow run.</summary>
public enum JobState
{
    Running,
    Succeeded,
    Failed,
    Cancelled,
    Interrupted
}
