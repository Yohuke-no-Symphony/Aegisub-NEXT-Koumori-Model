using System.ComponentModel;
using System.Diagnostics;
using System.Text;

namespace AegiNext.Koumori.Tools.Core;

internal sealed class WorkflowExecution(
    WorkflowStore store,
    WorkflowRequest request,
    IProgress<string>? progress)
{
    private readonly Lock outputGate = new();
    private readonly WorkflowProgress parser = new(request);
    private WorkflowJob job = null!;
    private string? lastError;

    internal async Task<WorkflowJob> RunAsync(CancellationToken cancellationToken)
    {
        var id = Guid.NewGuid().ToString("N");
        job = new(id, request, JobState.Running, DateTimeOffset.UtcNow, null, null, store.LogPath(id), "正在启动任务", null);
        await using var stream = new FileStream(job.LogPath, FileMode.CreateNew, FileAccess.Write, FileShare.Read);
        await using var log = new StreamWriter(stream, new UTF8Encoding(false), leaveOpen: true);
        log.AutoFlush = true;
        store.Save(job);
        if (cancellationToken.IsCancellationRequested || store.IsCancelled(job.Id))
        {
            return Complete(JobState.Cancelled, null, "任务已取消。");
        }
        try
        {
            using var process = new Process();
            process.StartInfo = WorkflowCommand.Build(store.Root, request);
            process.Start();
            var wasCancelled = await MonitorAsync(process, log, cancellationToken).ConfigureAwait(false);
            if (wasCancelled)
            {
                return Complete(JobState.Cancelled, process.ExitCode, "任务已取消。");
            }
            if (process.ExitCode != 0)
            {
                return Complete(JobState.Failed, process.ExitCode,
                    $"工作流退出码为 {process.ExitCode}。{lastError ?? "请查看任务日志。"}");
            }
            return Complete(JobState.Succeeded, process.ExitCode, parser.Completion);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or InvalidOperationException
                                      or Win32Exception or AggregateException or NotSupportedException)
        {
            return Complete(JobState.Failed, null, error.Message);
        }
    }

    private async Task<bool> MonitorAsync(Process process, StreamWriter log, CancellationToken token)
    {
        var stdout = PumpAsync(process.StandardOutput, log, false);
        var stderr = PumpAsync(process.StandardError, log, true);
        try
        {
            DateTime startedAt;
            try
            {
                startedAt = process.StartTime.ToUniversalTime();
            }
            catch (Exception error) when (error is InvalidOperationException or Win32Exception && process.HasExited)
            {
                return false;
            }
            lock (outputGate)
            {
                job = job with { ProcessId = process.Id, ProcessStartedAt = startedAt };
                store.Save(job);
            }
            var exit = process.WaitForExitAsync(CancellationToken.None);
            while (!exit.IsCompleted)
            {
                if (token.IsCancellationRequested || store.IsCancelled(job.Id))
                {
                    return true;
                }
                if (stdout.IsFaulted || stderr.IsFaulted)
                {
                    await (stdout.IsFaulted ? stdout : stderr).ConfigureAwait(false);
                }
                await Task.WhenAny(exit, Task.Delay(150, token)).ConfigureAwait(false);
            }
            await exit.ConfigureAwait(false);
            return false;
        }
        finally
        {
            try
            {
                if (!process.HasExited)
                {
                    process.Kill(entireProcessTree: true);
                }
            }
            catch (InvalidOperationException) when (process.HasExited)
            {
            }
            finally
            {
                await process.WaitForExitAsync(CancellationToken.None).ConfigureAwait(false);
                await Task.WhenAll(stdout, stderr).ConfigureAwait(false);
            }
        }
    }

    private async Task PumpAsync(StreamReader stream, StreamWriter log, bool error)
    {
        while (await stream.ReadLineAsync().ConfigureAwait(false) is { } line)
        {
            lock (outputGate)
            {
                var text = error ? $"[stderr] {line}" : line;
                log.WriteLine(text);
                if (parser.Parse(line, error) is { } update)
                {
                    job = job with { Message = update.Message, Progress = update.Progress ?? job.Progress };
                    store.Save(job);
                }
                else if (error && !string.IsNullOrWhiteSpace(line))
                {
                    lastError = line;
                }
                try
                {
                    progress?.Report(text);
                }
                catch (Exception errorFromObserver) when (errorFromObserver is InvalidOperationException or IOException
                                                          or OperationCanceledException)
                {
                    // Closing a viewer must not interrupt training or leave the output pipes undrained.
                }
            }
        }
    }

    private WorkflowJob Complete(JobState state, int? exitCode, string message)
    {
        job = job with
        {
            State = state,
            ExitCode = exitCode,
            FinishedAt = DateTimeOffset.UtcNow,
            Message = message,
            Progress = state == JobState.Succeeded ? 1 : job.Progress
        };
        store.Save(job);
        return job;
    }
}
