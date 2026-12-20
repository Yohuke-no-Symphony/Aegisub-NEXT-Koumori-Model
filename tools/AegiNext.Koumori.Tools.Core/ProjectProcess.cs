using System.Diagnostics;
using System.Text;

namespace AegiNext.Koumori.Tools.Core;

internal static class ProjectProcess
{
    internal static ProcessStartInfo Python(string root, string module)
    {
        var python = OperatingSystem.IsWindows()
            ? Path.Combine(root, ".venv", "Scripts", "python.exe")
            : Path.Combine(root, ".venv", "bin", "python");
        var searchPath = SampleImportEnvironment.SearchPath();
        var info = new ProcessStartInfo
        {
            FileName = python,
            WorkingDirectory = root,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        if (!File.Exists(python))
        {
            info.Environment["UV_CACHE_DIR"] = Path.Combine(root, ".cache", "uv");
            info.Environment["UV_PYTHON_INSTALL_DIR"] = Path.Combine(root, ".tools", "python");
            info.FileName = SampleImportEnvironment.FindOnPath("uv", searchPath)
                ?? throw new FileNotFoundException("未找到项目 Python 环境或 uv，请先执行 Setup。");
            foreach (var argument in new[] { "run", "--frozen", "--no-sync", "python" })
            {
                info.ArgumentList.Add(argument);
            }
        }
        info.Environment["PATH"] = searchPath;
        ConfigurePythonEnvironment(info);
        foreach (var argument in new[] { "-B", "-m", module, "--root", root })
        {
            info.ArgumentList.Add(argument);
        }
        return info;
    }

    internal static void ConfigurePythonEnvironment(ProcessStartInfo info)
    {
        info.Environment["PYTHONUTF8"] = "1";
        info.Environment["PYTHONIOENCODING"] = "utf-8";
        info.Environment["PYTHONUNBUFFERED"] = "1";
        info.Environment.TryAdd("ORT_DISABLE_TELEMETRY", "1");
    }

    internal static async Task<string> RunAsync(ProcessStartInfo info, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        using var process = Process.Start(info) ?? throw new InvalidOperationException($"无法启动 {info.FileName}。");
        using var stop = cancellationToken.Register(static state =>
        {
            try
            {
                ((Process)state!).Kill(entireProcessTree: true);
            }
            catch (InvalidOperationException)
            {
            }
        }, process);
        var output = process.StandardOutput.ReadToEndAsync();
        var errors = process.StandardError.ReadToEndAsync();
        await process.WaitForExitAsync(CancellationToken.None).ConfigureAwait(false);
        var json = await output.ConfigureAwait(false);
        var error = await errors.ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();
        if (process.ExitCode != 0)
        {
            throw new InvalidDataException(string.IsNullOrWhiteSpace(error)
                ? $"进程退出码为 {process.ExitCode}。" : error.Trim());
        }
        return json;
    }
}
