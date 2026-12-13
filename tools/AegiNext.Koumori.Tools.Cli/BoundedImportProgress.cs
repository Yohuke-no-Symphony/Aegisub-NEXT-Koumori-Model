using System.Text;
using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Cli;

/// <summary>合并后台日志并通过宿主主循环调度，关闭后丢弃迟到的刷新。</summary>
public sealed class BoundedImportProgress(Action<Action> dispatch, Action<string> append) : IProgress<SampleImportLog>, IDisposable
{
    /// <summary>单批待刷新的最大日志字符数。</summary>
    public const int CHARACTER_LIMIT = 100_000;
    private readonly object gate = new();
    private readonly StringBuilder pending = new();
    private bool scheduled;
    private bool disposed;

    /// <summary>在线程安全的有界缓冲中接受一条日志。</summary>
    public void Report(SampleImportLog value)
    {
        lock (gate)
        {
            if (disposed)
            {
                return;
            }
            var text = (value.IsError ? "错误：" : "") + value.Text + Environment.NewLine;
            if (text.Length >= CHARACTER_LIMIT)
            {
                pending.Clear();
                pending.Append(Tail(text));
            }
            else
            {
                pending.Append(text);
                if (pending.Length > CHARACTER_LIMIT)
                {
                    var remove = pending.Length - CHARACTER_LIMIT;
                    if (char.IsLowSurrogate(pending[remove]))
                    {
                        remove++;
                    }
                    pending.Remove(0, remove);
                }
            }
            if (!scheduled)
            {
                scheduled = true;
                dispatch(Flush);
            }
        }
    }

    /// <summary>由主循环同步刷出当前日志。</summary>
    public void Flush()
    {
        lock (gate)
        {
            if (!disposed && pending.Length > 0)
            {
                append(pending.ToString());
            }
            pending.Clear();
            scheduled = false;
        }
    }

    /// <summary>停止接受日志，已排队的刷新不再访问界面。</summary>
    public void Dispose()
    {
        lock (gate)
        {
            disposed = true;
            pending.Clear();
        }
    }

    /// <summary>保留尾部日志且不切开 UTF-16 代理项。</summary>
    public static string Tail(string text)
    {
        var remove = Math.Max(0, text.Length - CHARACTER_LIMIT);
        if (remove > 0 && char.IsLowSurrogate(text[remove]))
        {
            remove++;
        }
        return text[remove..];
    }
}
