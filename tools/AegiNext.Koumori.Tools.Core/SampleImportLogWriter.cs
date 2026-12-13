using System.Text;

namespace AegiNext.Koumori.Tools.Core;

internal sealed class SampleImportLogWriter : IAsyncDisposable
{
    private readonly StreamWriter writer;
    private readonly SemaphoreSlim gate = new(1, 1);

    private SampleImportLogWriter(string path, StreamWriter writer)
    {
        Path = path;
        this.writer = writer;
    }

    internal string Path { get; }
    internal Exception? Failure { get; private set; }

    internal static SampleImportLogWriter Create(string projectRoot)
    {
        var directory = System.IO.Path.Combine(projectRoot, "artifacts", "sample-import", "logs");
        ValidateRealDirectory(directory);
        Directory.CreateDirectory(directory);
        ValidateRealDirectory(directory);
        var path = System.IO.Path.Combine(directory, $"{DateTime.UtcNow:yyyyMMdd-HHmmss}-{Guid.NewGuid():N}.log");
        var stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.Read);
        return new(path, new(stream, new UTF8Encoding(false)) { AutoFlush = true });
    }

    internal async Task WriteAsync(string channel, string text)
    {
        await gate.WaitAsync().ConfigureAwait(false);
        try
        {
            if (Failure is null)
            {
                await writer.WriteLineAsync($"[{channel}] {text}").ConfigureAwait(false);
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ObjectDisposedException)
        {
            Failure = exception;
        }
        finally
        {
            gate.Release();
        }
    }

    /// <summary>Flushes the project-local log after both process streams have been drained.</summary>
    public async ValueTask DisposeAsync()
    {
        try
        {
            await writer.DisposeAsync().ConfigureAwait(false);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Failure ??= exception;
        }

        gate.Dispose();
    }

    private static void ValidateRealDirectory(string directory)
    {
        for (var current = new DirectoryInfo(directory); current is not null; current = current.Parent)
        {
            if (current.LinkTarget is not null ||
                (current.Exists && current.Attributes.HasFlag(FileAttributes.ReparsePoint)))
            {
                throw new IOException("日志目录及其父目录不能是符号链接或目录联接。");
            }
        }
    }
}
