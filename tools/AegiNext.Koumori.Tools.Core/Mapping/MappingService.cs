using System.Diagnostics;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace AegiNext.Koumori.Tools.Core;

/// <summary>Exchanges editable user templates and previews decisions with the Python training parser.</summary>
public sealed class MappingService(string projectRoot)
{
    private static readonly JsonSerializerOptions Options = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        RespectNullableAnnotations = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        WriteIndented = true
    };
    private readonly string root = Path.GetFullPath(projectRoot);

    /// <summary>Reads a portable JSON profile, preserving exact matches for blank ASS fields.</summary>
    public async Task<MappingProfile> LoadAsync(string path, CancellationToken cancellationToken = default)
    {
        var json = await File.ReadAllTextAsync(Path.GetFullPath(path, root), cancellationToken).ConfigureAwait(false);
        var profile = JsonSerializer.Deserialize<MappingProfile>(json, Options);
        Validate(profile);
        return profile!;
    }

    /// <summary>Saves a named template atomically. Replacing a file requires explicit caller consent.</summary>
    public async Task SaveAsync(string path, MappingProfile profile, bool overwrite = false,
        CancellationToken cancellationToken = default)
    {
        Validate(profile);
        var target = Path.GetFullPath(path, root);
        if (!string.Equals(Path.GetExtension(target), ".json", StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException("映射模板需要保存为 .json 文件。");
        }
        if (File.Exists(target) && overwrite)
        {
            if (string.Equals(Path.GetFileName(target), "mapping-profile.json", StringComparison.OrdinalIgnoreCase)
                && File.Exists(Path.Combine(Path.GetDirectoryName(target)!, "registration.json")))
            {
                throw new InvalidOperationException("已登记模板快照不能覆盖，请另存为新的模板。");
            }
            await LoadAsync(target, cancellationToken).ConfigureAwait(false);
        }
        var temporary = target + "." + Guid.NewGuid().ToString("N") + ".tmp";
        Directory.CreateDirectory(Path.GetDirectoryName(target)!);
        try
        {
            await File.WriteAllTextAsync(temporary, JsonSerializer.Serialize(profile, Options), cancellationToken)
                .ConfigureAwait(false);
            File.Move(temporary, target, overwrite);
        }
        finally
        {
            File.Delete(temporary);
        }
    }

    /// <summary>Saves a reusable template under the local, untracked data directory.</summary>
    public async Task<string> SaveLocalAsync(MappingProfile profile, string? editingPath = null,
        CancellationToken cancellationToken = default)
    {
        Validate(profile);
        var name = profile.Name.Trim();
        if (name.StartsWith('.') || name.EndsWith('.') || name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0
            || name.IndexOfAny(['/', '\\', ':', '*', '?', '"', '<', '>', '|']) >= 0)
        {
            throw new ArgumentException("模板名称不能包含路径、隐藏文件前缀或文件名禁用字符。");
        }
        var folder = Path.Combine(root, "data", "mappings");
        if (new DirectoryInfo(folder).LinkTarget is not null || new DirectoryInfo(Path.GetDirectoryName(folder)!).LinkTarget is not null)
        {
            throw new IOException("请使用工程内的普通目录保存模板。");
        }
        var path = Path.Combine(folder, name + ".json");
        var same = !string.IsNullOrWhiteSpace(editingPath) && Path.GetFullPath(editingPath, root) == path;
        if (File.Exists(path) && !same)
        {
            throw new IOException("本机已有同名模板，请先选中它进行编辑，或更换模板名称。");
        }
        await SaveAsync(path, profile, same, cancellationToken).ConfigureAwait(false);
        return path;
    }

    /// <summary>Uses the project's installed Python environment to inspect authored lines without importing.</summary>
    public async Task<IReadOnlyList<MappingPreviewRow>> PreviewAsync(string assPath, string? profilePath = null,
        CancellationToken cancellationToken = default)
    {
        return (await InspectAsync(assPath, profilePath, cancellationToken).ConfigureAwait(false)).Rows;
    }

    /// <summary>Lists local templates and resolves the best supported template if an ASS was supplied.</summary>
    public async Task<MappingInspection> InspectAsync(string? assPath = null, string? profilePath = null,
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(assPath) && !Directory.Exists(Path.Combine(root, "data", "mappings"))
            && !Directory.Exists(Path.Combine(root, "configs", "mappings")))
        {
            if (string.IsNullOrWhiteSpace(profilePath))
            {
                return new([], [], null, "none", []);
            }
            var manual = await LoadAsync(profilePath, cancellationToken).ConfigureAwait(false);
            var path = Path.GetFullPath(profilePath, root);
            return new([], [new(manual.Name, path, "manual", 0, 0)], path, "manual", []);
        }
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
        info.Environment["PYTHONUTF8"] = "1";
        info.Environment["PYTHONIOENCODING"] = "utf-8";
        foreach (var argument in new[] { "-B", "-m", "koumori.data.mapping", "--root", root })
        {
            info.ArgumentList.Add(argument);
        }
        if (!string.IsNullOrWhiteSpace(assPath))
        {
            info.ArgumentList.Add("--ass");
            info.ArgumentList.Add(Path.GetFullPath(assPath, root));
        }
        if (!string.IsNullOrWhiteSpace(profilePath))
        {
            info.ArgumentList.Add("--profile");
            info.ArgumentList.Add(Path.GetFullPath(profilePath, root));
        }

        cancellationToken.ThrowIfCancellationRequested();
        using var process = Process.Start(info) ?? throw new InvalidOperationException("无法启动 ASS 解析器。");
        var output = process.StandardOutput.ReadToEndAsync();
        var errors = process.StandardError.ReadToEndAsync();
        try
        {
            await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            try
            {
                process.Kill(entireProcessTree: true);
            }
            catch (InvalidOperationException)
            {
            }
            await process.WaitForExitAsync(CancellationToken.None).ConfigureAwait(false);
            await Task.WhenAll(output, errors).ConfigureAwait(false);
            throw;
        }
        var json = await output.ConfigureAwait(false);
        var error = await errors.ConfigureAwait(false);
        if (process.ExitCode != 0)
        {
            throw new InvalidDataException(error.Trim());
        }
        return JsonSerializer.Deserialize<MappingInspection>(json, Options)
            ?? throw new InvalidDataException("未获得映射预览。");
    }

    private static void Validate(MappingProfile? profile)
    {
        if (profile is not { SchemaVersion: 1, Rules: not null } || string.IsNullOrWhiteSpace(profile.Name))
        {
            throw new InvalidDataException("映射模板需要名称、规则列表和受支持的版本。");
        }
        foreach (var rule in profile.Rules)
        {
            if (rule is null || string.IsNullOrWhiteSpace(rule.Style) || rule.Role is null || rule.Language is null ||
                rule.Domain is not ("speech" or "singing" or "unknown") ||
                rule.Usage is not ("primary" or "translation" or "ignore" or "pending"))
            {
                throw new InvalidDataException("请检查映射的样式、角色、语言、素材类型和用途。");
            }
        }
    }
}
