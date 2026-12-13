using System.ComponentModel;
using System.Diagnostics;
using System.Text.Json;

namespace AegiNext.Koumori.Tools.Core;

/// <summary>Executes the project's AddSample script with literal arguments and project-local diagnostic logs.</summary>
public sealed class PowerShellSampleImportService : ISampleImportService
{
    /// <summary>Imports a checked media/ASS pair, waiting for exit and both output streams before returning.</summary>
    public async Task<SampleImportResult> ImportAsync(
        SampleImportRequest request,
        IProgress<SampleImportLog>? progress = null,
        CancellationToken cancellationToken = default)
    {
        if (cancellationToken.IsCancellationRequested)
        {
            return Cancelled(null, null);
        }

        SampleImportRequest normalized;
        try
        {
            normalized = SampleImportCommandBuilder.Validate(request);
        }
        catch (Exception exception) when (exception is ArgumentException or IOException or UnauthorizedAccessException)
        {
            return new(false, false, null, "ValidationFailed", exception.Message);
        }

        SampleImportLogWriter log;
        try
        {
            log = SampleImportLogWriter.Create(normalized.ProjectRoot);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ArgumentException)
        {
            return new(false, false, null, "Failed", $"无法在项目内创建导入日志：{exception.Message}");
        }

        await using (log.ConfigureAwait(false))
        {
            try
            {
                using var workspace = new WorkflowManager(normalized.ProjectRoot).AcquireWorkspaceLock();
                var searchPath = SampleImportEnvironment.SearchPath();
                var executable = SampleImportEnvironment.FindPowerShell(normalized, searchPath);
                if (executable is null)
                {
                    const string message = "未找到 PowerShell 7（pwsh）。请安装 PowerShell 7，或指定其可执行文件路径。";
                    await log.WriteAsync("service", message).ConfigureAwait(false);
                    Report(progress, new(message, true));
                    return new(false, false, null, "DependencyMissing", message, LogPath: log.Path);
                }

                var startInfo = SampleImportCommandBuilder.Build(normalized, executable, searchPath);
                await log.WriteAsync("service", JsonSerializer.Serialize(new
                {
                    startInfo.FileName, startInfo.WorkingDirectory, Arguments = startInfo.ArgumentList.ToArray()
                })).ConfigureAwait(false);
                if (cancellationToken.IsCancellationRequested)
                {
                    return Cancelled(null, log.Path);
                }

                using var process = new Process { StartInfo = startInfo };
                try
                {
                    process.Start();
                }
                catch (Exception exception) when (exception is Win32Exception or InvalidOperationException or IOException)
                {
                    await log.WriteAsync("service", exception.Message).ConfigureAwait(false);
                    return new(false, false, null, "Failed", $"无法启动 PowerShell：{exception.Message}", LogPath: log.Path);
                }

                var parser = new SampleImportOutputParser();
                var errors = new Queue<string>();
                var stdout = PumpAsync(process.StandardOutput, false, parser, log, progress, errors);
                var stderr = PumpAsync(process.StandardError, true, parser, log, progress, errors);
                var cancelled = false;
                string? cancellationFailure = null;
                try
                {
                    await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
                {
                    cancelled = true;
                    try
                    {
                        process.Kill(entireProcessTree: true);
                    }
                    catch (InvalidOperationException)
                    {
                    }
                    catch (Exception exception) when (exception is Win32Exception or AggregateException or NotSupportedException)
                    {
                        cancellationFailure = $"无法确认完整进程树已停止：{exception.Message}。正在等待现有进程退出，登记结果待确认。";
                        await log.WriteAsync("service", cancellationFailure).ConfigureAwait(false);
                        Report(progress, new(cancellationFailure, true));
                    }

                    await process.WaitForExitAsync(CancellationToken.None).ConfigureAwait(false);
                }

                var streamFailures = await Task.WhenAll(stdout, stderr).ConfigureAwait(false);
                var exitCode = process.ExitCode;
                if (cancelled || cancellationToken.IsCancellationRequested)
                {
                    var result = Cancelled(exitCode, log.Path, cancellationFailure);
                    await log.WriteAsync("service", result.Message).ConfigureAwait(false);
                    return result;
                }

                if (exitCode != 0)
                {
                    var detail = errors.Count == 0 ? "请查看导入日志。" : string.Join(Environment.NewLine, errors);
                    return new(false, false, exitCode, "Failed", $"导入脚本失败（退出码 {exitCode}）：{detail}", LogPath: log.Path);
                }

                if (log.Failure is not null)
                {
                    return new(false, false, exitCode, "Failed",
                        $"导入日志写入失败，登记可能已提交，请重试确认：{log.Failure.Message}", LogPath: log.Path);
                }

                if (streamFailures.Any(failure => failure is not null))
                {
                    return new(false, false, exitCode, "Failed",
                        $"导入输出读取失败，登记可能已提交，请重试确认：{string.Join(Environment.NewLine, streamFailures.OfType<string>())}",
                        LogPath: log.Path);
                }

                try
                {
                    var output = parser.Parse(normalized.ProjectRoot);
                    var message = output.Status switch
                    {
                        "Registered" => "样本已导入并登记。",
                        "Revised" => "已更新现有样本的 ASS、覆盖和类型声明。",
                        _ => "相同样本已登记，无需重复导入。"
                    };
                    if (output.SupervisedEvents is { } count)
                    {
                        message += $" 可训练 {count} 条。";
                    }
                    if (output.PendingEvents > 0)
                    {
                        message += $" {output.PendingEvents} 行待复核，相关区间已排除。";
                    }
                    return new(true, false, exitCode, output.Status, message, output.VideoPath, output.AssPath, log.Path,
                        output.AudioStreamIndex, output.PendingEvents, output.SupervisedEvents);
                }
                catch (Exception exception) when (exception is InvalidDataException or ArgumentException or IOException)
                {
                    await log.WriteAsync("service", exception.Message).ConfigureAwait(false);
                    return new(false, false, exitCode, "InvalidOutput", exception.Message, LogPath: log.Path);
                }
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ArgumentException or Win32Exception or InvalidOperationException)
            {
                await log.WriteAsync("service", exception.Message).ConfigureAwait(false);
                return new(false, false, null, "Failed", exception.Message, LogPath: log.Path);
            }
        }
    }

    private static async Task<string?> PumpAsync(StreamReader reader, bool isError, SampleImportOutputParser parser,
        SampleImportLogWriter log, IProgress<SampleImportLog>? progress, Queue<string> errors)
    {
        try
        {
            while (await reader.ReadLineAsync().ConfigureAwait(false) is { } line)
            {
                if (isError)
                {
                    errors.Enqueue(line);
                    while (errors.Count > 6)
                    {
                        errors.Dequeue();
                    }
                }
                else
                {
                    parser.AddLine(line);
                }

                await log.WriteAsync(isError ? "stderr" : "stdout", line).ConfigureAwait(false);
                Report(progress, new(line, isError));
            }

            return null;
        }
        catch (Exception exception) when (exception is IOException or ObjectDisposedException)
        {
            reader.Dispose();
            var message = $"{(isError ? "stderr" : "stdout")} 读取失败：{exception.Message}";
            await log.WriteAsync("service", message).ConfigureAwait(false);
            Report(progress, new(message, true));
            return message;
        }
    }

    private static void Report(IProgress<SampleImportLog>? progress, SampleImportLog line)
    {
        try
        {
            progress?.Report(line);
        }
        catch (Exception)
        {
        }
    }

    private static SampleImportResult Cancelled(int? exitCode, string? logPath, string? cancellationFailure = null)
    {
        var message = cancellationFailure is null
            ? "已取消导入。登记可能已提交，可重新导入以确认结果。"
            : $"取消时无法确认完整进程树已停止；主进程及输出流现已退出。登记可能已提交，可重新导入以确认结果。{cancellationFailure}";
        return new(false, true, exitCode, "Cancelled", message, LogPath: logPath);
    }
}
