namespace AegiNext.Koumori.Tools.Cli;

internal sealed class ConsoleCancellation : IDisposable
{
    private readonly CancellationTokenSource source = new();
    private readonly Lock gate = new();
    private bool disposed;

    internal ConsoleCancellation()
    {
        Console.CancelKeyPress += Cancel;
    }

    internal CancellationToken Token => source.Token;

    private void Cancel(object? sender, ConsoleCancelEventArgs args)
    {
        lock (gate)
        {
            if (!disposed)
            {
                args.Cancel = true;
                source.Cancel();
            }
        }
    }

    public void Dispose()
    {
        Console.CancelKeyPress -= Cancel;
        lock (gate)
        {
            if (!disposed)
            {
                disposed = true;
                source.Dispose();
            }
        }
    }
}
