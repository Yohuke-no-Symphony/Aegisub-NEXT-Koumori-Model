using System.ComponentModel;
using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace AegiNext.Koumori.Tools.Core;

internal sealed class WorkflowStore
{
    private static readonly JsonSerializerOptions Options = new(JsonSerializerDefaults.Web)
    {
        RespectNullableAnnotations = true,
        RespectRequiredConstructorParameters = true,
        Converters = { new JsonStringEnumConverter() }
    };
    private readonly string workspace;
    private readonly string jobs;

    internal WorkflowStore(string root)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(root);
        Root = Path.GetFullPath(root);
        if (!File.Exists(Path.Combine(Root, "scripts", "koumori.ps1")) ||
            !File.Exists(Path.Combine(Root, "configs", "corpus.json")))
        {
            throw new ArgumentException("项目目录必须包含 scripts/koumori.ps1 和 configs/corpus.json。");
        }
        workspace = Path.Combine(Root, "artifacts", "workflow");
        jobs = Path.Combine(workspace, "jobs");
    }

    internal string Root { get; }

    internal IDisposable AcquireWorkspaceLock()
    {
        var handle = TryAcquire() ?? throw new InvalidOperationException("当前工作区已有任务正在运行。");
        try
        {
            foreach (var job in Enumerate().Where(job => job.State == JobState.Running))
            {
                if (Recover(job).State == JobState.Running)
                {
                    throw new InvalidOperationException("上一次工作流的进程仍在运行，请等待其退出。");
                }
            }
            return handle;
        }
        catch
        {
            handle.Dispose();
            throw;
        }
    }

    internal IReadOnlyList<WorkflowJob> ListJobs()
    {
        CheckDirectories();
        if (!Directory.Exists(jobs))
        {
            return [];
        }
        var entries = Enumerate().ToArray();
        if (entries.Any(job => job.State == JobState.Running))
        {
            using var handle = TryAcquire();
            if (handle is not null)
            {
                entries = Enumerate().Select(Recover).ToArray();
            }
        }
        return entries.OrderByDescending(job => job.StartedAt).ToArray();
    }

    internal bool Cancel(string id)
    {
        if (!IsValidId(id))
        {
            return false;
        }
        CheckDirectories();
        if (Read(id)?.State != JobState.Running)
        {
            return false;
        }
        using (var handle = TryAcquire())
        {
            if (handle is not null)
            {
                if (Read(id) is { } abandoned)
                {
                    Recover(abandoned);
                }
                return false;
            }
        }
        var signal = SignalPath(id);
        try
        {
            using var file = new FileStream(signal, FileMode.CreateNew, FileAccess.Write, FileShare.Read);
        }
        catch (IOException) when (File.Exists(signal))
        {
            return true;
        }
        var state = Read(id)?.State;
        if (state == JobState.Running)
        {
            return true;
        }
        File.Delete(signal);
        return state == JobState.Cancelled;
    }

    internal bool IsCancelled(string id)
    {
        return File.Exists(SignalPath(id));
    }

    internal string ReadLog(string id, int lines)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(lines);
        if (!IsValidId(id))
        {
            throw new ArgumentException("无效的任务编号。", nameof(id));
        }
        CheckDirectories();
        var path = LogPath(id);
        ThrowIfLink(new FileInfo(path));
        using var stream = OpenForRead(path);
        var end = stream.Length;
        var cursor = end;
        Span<byte> block = stackalloc byte[4096];
        while (cursor > 0)
        {
            var length = (int)Math.Min(cursor, block.Length);
            cursor -= length;
            stream.Position = cursor;
            stream.ReadExactly(block[..length]);
            for (var index = length - 1; index >= 0; index--)
            {
                if (block[index] == '\n' && cursor + index != end - 1 && --lines == 0)
                {
                    cursor += index + 1;
                    break;
                }
            }
            if (lines == 0)
            {
                break;
            }
        }
        stream.Position = cursor;
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return reader.ReadToEnd().TrimEnd('\r', '\n');
    }

    internal string LogPath(string id)
    {
        return Path.Combine(jobs, id + ".log");
    }

    internal void Save(WorkflowJob job)
    {
        var path = JobPath(job.Id);
        var temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllBytes(temporary, JsonSerializer.SerializeToUtf8Bytes(job, Options));
            File.Move(temporary, path, true);
            if (job.State != JobState.Running)
            {
                File.Delete(SignalPath(job.Id));
            }
        }
        finally
        {
            File.Delete(temporary);
        }
    }

    private FileStream? TryAcquire()
    {
        CheckDirectories();
        Directory.CreateDirectory(jobs);
        CheckDirectories();
        var path = Path.Combine(workspace, ".workspace.lock");
        ThrowIfLink(new FileInfo(path));
        try
        {
            return new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        }
        catch (IOException) when (File.Exists(path))
        {
            return null;
        }
    }

    private WorkflowJob Recover(WorkflowJob job)
    {
        if (job.State != JobState.Running)
        {
            return job;
        }
        if (IsWorkerAlive(job))
        {
            return job with { Message = "原客户端已断开，工作流进程仍在运行，等待退出后再操作。" };
        }
        var interrupted = job with
        {
            State = JobState.Interrupted,
            FinishedAt = DateTimeOffset.UtcNow,
            ExitCode = null,
            Message = "任务意外中断，请检查日志后重新运行。"
        };
        Save(interrupted);
        return interrupted;
    }

    private static bool IsWorkerAlive(WorkflowJob job)
    {
        if (job.ProcessId is not > 0 || !job.ProcessStartedAt.HasValue)
        {
            return false;
        }
        try
        {
            using var process = Process.GetProcessById(job.ProcessId.Value);
            return !process.HasExited && process.StartTime.ToUniversalTime() == job.ProcessStartedAt.Value.UtcDateTime;
        }
        catch (Exception error) when (error is ArgumentException or InvalidOperationException)
        {
            return false;
        }
        catch (Win32Exception)
        {
            return true;
        }
    }

    private IEnumerable<WorkflowJob> Enumerate()
    {
        foreach (var file in Directory.EnumerateFiles(jobs, "*.json"))
        {
            var id = Path.GetFileNameWithoutExtension(file);
            if (IsValidId(id) && Read(id) is { } job)
            {
                yield return job;
            }
        }
    }

    private WorkflowJob? Read(string id)
    {
        var path = JobPath(id);
        if (!File.Exists(path))
        {
            return null;
        }
        ThrowIfLink(new FileInfo(path));
        try
        {
            using var stream = OpenForRead(path);
            var job = JsonSerializer.Deserialize<WorkflowJob>(stream, Options);
            return job?.Id == id && Enum.IsDefined(job.State) && Enum.IsDefined(job.Request.Stage)
                ? job with { LogPath = LogPath(id) }
                : null;
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private static FileStream OpenForRead(string path)
    {
        return new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
    }

    private static bool IsValidId(string id)
    {
        return Guid.TryParseExact(id, "N", out _) && id.Length == 32;
    }

    private string JobPath(string id)
    {
        return Path.Combine(jobs, id + ".json");
    }

    private string SignalPath(string id)
    {
        return Path.Combine(jobs, id + ".cancel");
    }

    private void CheckDirectories()
    {
        ThrowIfLink(new DirectoryInfo(Path.Combine(Root, "artifacts")));
        ThrowIfLink(new DirectoryInfo(workspace));
        ThrowIfLink(new DirectoryInfo(jobs));
    }

    private static void ThrowIfLink(FileSystemInfo path)
    {
        if (path.LinkTarget is not null || path.Exists && path.Attributes.HasFlag(FileAttributes.ReparsePoint))
        {
            throw new IOException("工作流任务目录和文件不能是符号链接或目录联接。");
        }
    }
}
