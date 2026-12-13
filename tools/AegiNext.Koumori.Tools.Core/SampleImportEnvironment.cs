namespace AegiNext.Koumori.Tools.Core;

internal static class SampleImportEnvironment
{
    internal static string SearchPath()
    {
        var paths = new List<string>();
        AddPath(paths, Environment.GetEnvironmentVariable("PATH"));
        var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        AddDirectory(paths, home, ".local", "bin");
        AddDirectory(paths, home, ".cargo", "bin");
        if (OperatingSystem.IsWindows())
        {
            AddPath(paths, Environment.GetEnvironmentVariable("PATH", EnvironmentVariableTarget.User));
            AddPath(paths, Environment.GetEnvironmentVariable("PATH", EnvironmentVariableTarget.Machine));
            var local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            AddDirectory(paths, local, "Microsoft", "WinGet", "Links");
            AddDirectory(paths, local, "Microsoft", "WindowsApps");
            AddDirectory(paths, local, "Programs", "uv");
            AddDirectory(paths, local, "Programs", "ffmpeg", "bin");
            AddDirectory(paths, home, "scoop", "shims");
            AddDirectory(paths, home, "scoop", "apps", "ffmpeg", "current", "bin");
            AddDirectory(paths, Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData), "chocolatey", "bin");
            foreach (var programFiles in ProgramFilesDirectories())
            {
                AddDirectory(paths, programFiles, "PowerShell", "7");
                AddDirectory(paths, programFiles, "PowerShell", "7-lts");
                AddDirectory(paths, programFiles, "ffmpeg", "bin");
            }
        }
        else
        {
            foreach (var directory in new[] { "/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin" })
            {
                paths.Add(directory);
            }
        }

        var comparer = OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal;
        return string.Join(Path.PathSeparator, paths.Distinct(comparer));
    }

    internal static string? FindPowerShell(SampleImportRequest request, string searchPath)
    {
        var explicitPath = request.PowerShellPath;
        if (!string.IsNullOrWhiteSpace(explicitPath))
        {
            if (Path.IsPathRooted(explicitPath) || explicitPath.Contains(Path.DirectorySeparatorChar) ||
                explicitPath.Contains(Path.AltDirectorySeparatorChar))
            {
                var path = Path.GetFullPath(explicitPath, request.ProjectRoot);
                return File.Exists(path) ? path : null;
            }

            return FindOnPath(explicitPath, searchPath);
        }

        return FindPowerShell(searchPath);
    }

    internal static string? FindPowerShell(string searchPath)
    {
        return FindOnPath(OperatingSystem.IsWindows() ? "pwsh.exe" : "pwsh", searchPath);
    }

    internal static string? FindOnPath(string executable, string searchPath)
    {
        foreach (var directory in searchPath.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            var path = Path.Combine(directory, executable);
            if (File.Exists(path))
            {
                return path;
            }

            if (OperatingSystem.IsWindows() && Path.GetExtension(executable).Length == 0 && File.Exists(path + ".exe"))
            {
                return path + ".exe";
            }
        }

        return null;
    }

    private static IEnumerable<string> ProgramFilesDirectories()
    {
        return new[]
        {
            Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
            Environment.GetEnvironmentVariable("ProgramW6432"),
            Environment.GetEnvironmentVariable("ProgramFiles"),
            Environment.GetEnvironmentVariable("ProgramFiles(x86)")
        }.OfType<string>().Where(path => !string.IsNullOrWhiteSpace(path));
    }

    private static void AddDirectory(List<string> paths, string root, params string[] segments)
    {
        if (!string.IsNullOrWhiteSpace(root))
        {
            paths.Add(Path.Combine([root, .. segments]));
        }
    }

    private static void AddPath(List<string> paths, string? searchPath)
    {
        foreach (var value in (searchPath ?? "").Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            var expanded = Environment.ExpandEnvironmentVariables(value.Trim().Trim('"'));
            if (!string.IsNullOrWhiteSpace(expanded) && Path.IsPathRooted(expanded))
            {
                paths.Add(expanded);
            }
        }
    }
}
