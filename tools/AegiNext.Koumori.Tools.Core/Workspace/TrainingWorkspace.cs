using System.Security.Cryptography;
using System.Text.Json;

namespace AegiNext.Koumori.Tools.Core;

/// <summary>Reads existing Koumori outputs without initializing Python, loading media or changing state.</summary>
public sealed class TrainingWorkspace(string projectRoot)
{
    private readonly string root = Path.GetFullPath(projectRoot);

    /// <summary>Reads the configured source inventory and discovers available versions.</summary>
    public async Task<WorkspaceSnapshot> ReadAsync(CancellationToken cancellationToken = default)
    {
        var configs = Path.Combine(root, "configs");
        var settings = await File.ReadAllBytesAsync(Path.Combine(configs, "corpus.json"), cancellationToken).ConfigureAwait(false);
        using var config = JsonDocument.Parse(settings);
        var source = Path.GetFullPath(Text(config.RootElement, "source_root") ?? "../data/source", configs);
        var manifest = Path.GetFullPath(Text(config.RootElement, "source_manifest") ?? "../data/source-manifest.json", configs);
        var (quarantine, quarantineHash) = await QuarantineAsync(cancellationToken).ConfigureAwait(false);
        var samples = new List<SampleEntry>();
        string? hash = null;
        if (File.Exists(manifest))
        {
            var bytes = await File.ReadAllBytesAsync(manifest, cancellationToken).ConfigureAwait(false);
            hash = Convert.ToHexStringLower(SHA256.HashData(bytes));
            using var document = JsonDocument.Parse(bytes);
            foreach (var item in ArrayField(document.RootElement, "items"))
            {
                cancellationToken.ThrowIfCancellationRequested();
                var video = LocalPath(item, "video_path", source);
                quarantine.TryGetValue(Text(item, "video_sha256") ?? "", out var reason);
                samples.Add(new(Text(item, "display_title") ?? Path.GetFileNameWithoutExtension(video),
                    video, LocalPath(item, "ass_path", source), reason is null ? Text(item, "completeness") ?? "unknown" : "quarantined",
                    Number(item, "duration_seconds") ?? 0,
                    Count(item, "supervised_recovered_event_count") ?? Count(item, "recovered_event_count") ?? 0,
                    Count(item, "audio_stream_index") ?? 0, Count(item, "pending_events") ?? 0,
                    Text(item, "mapping_profile_path") is null ? null : LocalPath(item, "mapping_profile_path", root),
                    Text(item, "ass_path"), Text(item, "domain"), reason));
            }
        }

        using var model = await OptionalJsonAsync(Path.Combine(root, "artifacts", "model", "manifest.json"),
            cancellationToken).ConfigureAwait(false);
        using var baseline = await OptionalJsonAsync(Path.Combine(root, "data", "generation.json"), cancellationToken)
            .ConfigureAwait(false);
        var required = await RequiredSourcesAsync(cancellationToken).ConfigureAwait(false);
        var prepared = new List<string>();
        var contextBases = new List<string>();
        var stale = new List<string>();
        foreach (var version in Versions("prepared", "corpus.json"))
        {
            var corpusPath = Path.Combine(root, "artifacts", "prepared", version, "corpus.json");
            using var corpus = await ReadJsonAsync(corpusPath, cancellationToken).ConfigureAwait(false);
            var identity = Field(corpus.RootElement, "input_identity");
            if (Text(identity, "quarantine_sha256") != quarantineHash
                || !AcceptsSources(corpus.RootElement, quarantine, required))
            {
                stale.Add(version);
                continue;
            }

            prepared.Add(version);
            if (File.Exists(Path.Combine(root, "artifacts", "context", version, "corpus.json")))
            {
                var acousticPath = Path.Combine(root, "artifacts", "runs", version, "package", "manifest.json");
                using var acoustic = await OptionalJsonAsync(acousticPath, cancellationToken).ConfigureAwait(false);
                if (Count(acoustic?.RootElement ?? default, "schemaVersion") == 1)
                {
                    contextBases.Add(version);
                }
            }
        }
        return new(samples, Versions("analyses", "analysis.json"), prepared,
            Versions("runs", "configuration.json", "selected.json", "quality-acceptance.json", "validation-quality.json",
                "contextual-summary.json", "summary.json", Path.Combine("package", "manifest.json")),
            Text(model?.RootElement ?? default, "modelVersion") ?? "", hash, Convert.ToHexStringLower(SHA256.HashData(settings)),
            quarantineHash)
        {
            BaselineVersion = Text(baseline?.RootElement ?? default, "baseline"),
            ContextBases = contextBases,
            StalePrepared = stale
        };
    }

    private async Task<HashSet<string>> RequiredSourcesAsync(CancellationToken token)
    {
        using var required = await OptionalJsonAsync(Path.Combine(root, "data", "training-sources.json"), token)
            .ConfigureAwait(false);
        if (required is null)
        {
            return [];
        }
        if (Count(required.RootElement, "schema_version") != 1)
        {
            throw new InvalidDataException("不支持此训练来源清单版本。");
        }
        var result = new HashSet<string>();
        foreach (var digest in ArrayField(required.RootElement, "media_sha256"))
        {
            if (digest.GetString() is not { Length: 64 } hash || !hash.All(char.IsAsciiHexDigitLower))
            {
                throw new InvalidDataException("训练来源清单中的媒体哈希无效。");
            }
            result.Add(hash);
        }
        return result;
    }

    private static bool AcceptsSources(JsonElement corpus, Dictionary<string, string> quarantine, HashSet<string> required)
    {
        if (quarantine.Count == 0 && required.Count == 0)
        {
            return true;
        }
        if (Field(corpus, "recordings") is not { ValueKind: JsonValueKind.Array } records)
        {
            return false;
        }
        var remaining = new HashSet<string>(required);
        var requiredGroups = new HashSet<string>();
        var heldOut = new HashSet<string>();
        foreach (var item in records.EnumerateArray())
        {
            var digest = Text(item, "media_sha256");
            if (digest is not { Length: 64 } || quarantine.ContainsKey(digest))
            {
                return false;
            }
            var group = Text(item, "source_group_id") ?? digest;
            if (remaining.Remove(digest))
            {
                requiredGroups.Add(group);
            }
            if (Text(item, "split") != "train")
            {
                heldOut.Add(group);
            }
        }
        return remaining.Count == 0 && !requiredGroups.Overlaps(heldOut);
    }

    private async Task<(Dictionary<string, string> Reasons, string? Hash)> QuarantineAsync(CancellationToken token)
    {
        var path = Path.Combine(root, "data", "quarantine.json");
        var reasons = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (!File.Exists(path))
        {
            return (reasons, null);
        }

        var bytes = await File.ReadAllBytesAsync(path, token).ConfigureAwait(false);
        using var document = JsonDocument.Parse(bytes);
        if (Count(document.RootElement, "schema_version") != 1)
        {
            throw new InvalidDataException("不支持此隔离清单版本。");
        }
        foreach (var item in ArrayField(document.RootElement, "items"))
        {
            var digest = Text(item, "video_sha256");
            if (digest is not { Length: 64 } || !digest.All(char.IsAsciiHexDigitLower) ||
                !reasons.TryAdd(digest, Text(item, "reason") ?? "已隔离"))
            {
                throw new InvalidDataException("隔离清单中的媒体哈希无效或重复。");
            }
        }
        return (reasons, Convert.ToHexStringLower(SHA256.HashData(bytes)));
    }

    /// <summary>Returns the selected version's coverage and exclusions for review.</summary>
    public async Task<AnalysisReport> ReadAnalysisAsync(string version, CancellationToken cancellationToken = default)
    {
        WorkflowCommand.ValidateVersion(version);
        var path = Path.Combine(root, "artifacts", "analyses", version, "analysis.json");
        using var document = await ReadJsonAsync(path, cancellationToken).ConfigureAwait(false);
        var report = document.RootElement;
        var rows = new List<AnalysisRow>();
        foreach (var item in ArrayField(report, "recordings"))
        {
            cancellationToken.ThrowIfCancellationRequested();
            rows.Add(new(Text(item, "title") ?? Text(item, "video") ?? "", Text(item, "completeness") ?? "unknown",
                Count(item, "within_checked_coverage") ?? Count(item, "recovered_events") ?? 0,
                Count(item, "structural_exclusions") ?? 0, Count(item, "outside_checked_coverage") ?? 0,
                Count(item, "pending_events") ?? 0, Count(item, "overlap_events") ?? 0, Text(item, "ass") ?? "",
                Count(item, "overlap_events") is not null, Pending(item)));
        }
        if (Count(report, "pair_count") != rows.Count)
        {
            throw new InvalidDataException($"分析记录数与汇总不符，请检查 {path}");
        }
        var domains = Field(report, "domain_event_counts");
        return new(version, rows, rows.Count, Count(report, "partial_pairs") ?? 0, Count(domains, "speech") ?? 0,
            Count(domains, "singing") ?? 0, rows.Sum(item => item.PendingEvents), Number(report, "known_seconds") ?? 0,
            Field(report, "valid").ValueKind == JsonValueKind.True,
            Text(Field(report, "input_identity"), "source_manifest_sha256"),
            Text(Field(report, "input_identity"), "config_sha256"),
            Text(Field(report, "input_identity"), "quarantine_sha256"));
    }

    /// <summary>Reads selection and evaluation results without interpreting an unfinished run as accepted.</summary>
    public async Task<RunReport> ReadRunAsync(string version, CancellationToken cancellationToken = default)
    {
        WorkflowCommand.ValidateVersion(version);
        var path = Path.Combine(root, "artifacts", "runs", version);
        using var selected = await OptionalJsonAsync(Path.Combine(path, "selected.json"), cancellationToken).ConfigureAwait(false);
        using var quality = await OptionalJsonAsync(Path.Combine(path, "quality-acceptance.json"), cancellationToken)
            .ConfigureAwait(false) ?? await OptionalJsonAsync(Path.Combine(path, "validation-quality.json"), cancellationToken)
            .ConfigureAwait(false);
        if (selected is null)
        {
            using var context = await OptionalJsonAsync(Path.Combine(path, "contextual-summary.json"), cancellationToken)
                .ConfigureAwait(false);
            if (context is not null)
            {
                var result = context.RootElement;
                var best = Field(result, "selected");
                return new(version, null, Count(result, "selected_epoch"), Number(best, "segment_f1_50ms"),
                    Number(best, "mean_iou"), Text(quality?.RootElement ?? default, "status"), Text(result, "status"),
                    BaselineF1: Number(Field(result, "baseline"), "segment_f1_50ms"));
            }
            using var summary = await OptionalJsonAsync(Path.Combine(path, "summary.json"), cancellationToken)
                .ConfigureAwait(false);
            if (summary is not null && Field(summary.RootElement, "runs") is { ValueKind: JsonValueKind.Array } runs)
            {
                using var baseline = await OptionalJsonAsync(Path.Combine(path, "baseline.json"), cancellationToken)
                    .ConfigureAwait(false);
                return new(version, null, null, null, null, Text(quality?.RootElement ?? default, "status"),
                    Text(summary.RootElement, "status"), runs.GetArrayLength(),
                    Number(baseline?.RootElement ?? default, "macro_f1_50ms"));
            }
        }
        using var package = await OptionalJsonAsync(Path.Combine(path, "package", "manifest.json"), cancellationToken)
            .ConfigureAwait(false);
        var acceptance = Field(Field(package?.RootElement ?? default, "training"), "qualityAcceptance");
        var metrics = selected?.RootElement ?? default;
        return new(version, Count(metrics, "seed"), Count(metrics, "epochs_completed"), Number(metrics, "macro_f1_50ms"),
            Number(metrics, "macro_iou"), Text(acceptance, "status") ?? Text(quality?.RootElement ?? default, "status"));
    }

    private string[] Versions(string section, params string[] files)
    {
        var directory = new DirectoryInfo(Path.Combine(root, "artifacts", section));
        if (!directory.Exists)
        {
            return [];
        }

        return directory.EnumerateDirectories()
            .Where(item => char.IsAsciiLetterOrDigit(item.Name[0]) && files.Any(file => File.Exists(Path.Combine(item.FullName, file))))
            .OrderByDescending(item => item.LastWriteTimeUtc)
            .ThenByDescending(item => item.Name, StringComparer.Ordinal)
            .Select(item => item.Name).ToArray();
    }

    private static async Task<JsonDocument?> OptionalJsonAsync(string path, CancellationToken token)
    {
        return File.Exists(path) ? await ReadJsonAsync(path, token).ConfigureAwait(false) : null;
    }

    private static async Task<JsonDocument> ReadJsonAsync(string path, CancellationToken token)
    {
        await using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read | FileShare.Delete,
            4096, FileOptions.Asynchronous | FileOptions.SequentialScan);
        return await JsonDocument.ParseAsync(stream, cancellationToken: token).ConfigureAwait(false);
    }

    private static IReadOnlyList<ReviewIssue> Pending(JsonElement item)
    {
        if (Field(item, "pending") is not { ValueKind: JsonValueKind.Array } pending)
        {
            return [];
        }
        return pending.EnumerateArray().Select(row =>
        {
            var source = Field(row, "source");
            return new ReviewIssue(Count(row, "line") ?? 0, Number(row, "start") ?? 0, Number(row, "end") ?? 0,
                Text(row, "reason") ?? "", Text(source, "style") ?? "", Text(source, "actor") ?? "",
                Text(source, "text") ?? "");
        }).ToArray();
    }

    private static string LocalPath(JsonElement item, string key, string source)
    {
        var path = Text(item, key);
        if (string.IsNullOrWhiteSpace(path) || Path.IsPathRooted(path) || path.Split('/', '\\').Contains(".."))
        {
            throw new InvalidDataException($"样本清单中的 {key} 必须是素材目录内的相对路径。");
        }
        return Path.GetFullPath(path, source);
    }

    private static JsonElement.ArrayEnumerator ArrayField(JsonElement item, string key)
    {
        var array = Field(item, key);
        return array.ValueKind == JsonValueKind.Array
            ? array.EnumerateArray()
            : throw new InvalidDataException($"文件缺少 {key} 数组。");
    }

    private static JsonElement Field(JsonElement item, string key)
    {
        return item.ValueKind == JsonValueKind.Object && item.TryGetProperty(key, out var value) ? value : default;
    }

    private static string? Text(JsonElement item, string key)
    {
        var value = Field(item, key);
        return value.ValueKind == JsonValueKind.String ? value.GetString() : null;
    }

    private static int? Count(JsonElement item, string key)
    {
        var value = Field(item, key);
        return value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out var count) ? count : null;
    }

    private static double? Number(JsonElement item, string key)
    {
        var value = Field(item, key);
        return value.ValueKind == JsonValueKind.Number && value.TryGetDouble(out var number) ? number : null;
    }
}
