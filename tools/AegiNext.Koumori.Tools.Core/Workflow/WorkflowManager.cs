namespace AegiNext.Koumori.Tools.Core;

/// <summary>Runs and observes project-local training jobs across the desktop and command line.</summary>
public sealed class WorkflowManager(string projectRoot)
{
    private readonly WorkflowStore store = new(projectRoot);

    /// <summary>Runs a validated request until its process exits and both streams are drained.</summary>
    public Task<WorkflowJob> RunAsync(
        WorkflowRequest request,
        IProgress<string>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        return Task.Run(async () =>
        {
            var validated = WorkflowCommand.Validate(store.Root, request);
            using var workspace = AcquireWorkspaceLock();
            return await new WorkflowExecution(store, validated, progress).RunAsync(cancellationToken)
                .ConfigureAwait(false);
        }, CancellationToken.None);
    }

    /// <summary>Returns all job snapshots, newest first, including interrupted invocations.</summary>
    public IReadOnlyList<WorkflowJob> ListJobs()
    {
        return store.ListJobs();
    }

    /// <summary>Requests cancellation of one active job by its project-local identifier.</summary>
    public bool Cancel(string id)
    {
        return store.Cancel(id);
    }

    /// <summary>Reads the requested number of recent lines from a running or completed job.</summary>
    public string ReadLog(string id, int lines = 200)
    {
        return store.ReadLog(id, lines);
    }

    /// <summary>Excludes simultaneous imports or workflow writes from either client until disposed.</summary>
    public IDisposable AcquireWorkspaceLock()
    {
        return store.AcquireWorkspaceLock();
    }
}
