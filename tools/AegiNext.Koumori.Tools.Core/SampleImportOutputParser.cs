using System.Text;
using System.Text.Json;

namespace AegiNext.Koumori.Tools.Core;

internal sealed class SampleImportOutputParser
{
    private const int MAXIMUM_JSON_CHARACTERS = 16 * 1024 * 1024;
    private readonly StringBuilder candidate = new();
    private readonly List<string> documents = [];
    private int depth;
    private bool inString;
    private bool escaped;
    private bool capturing;
    private bool invalid;

    internal void AddLine(string line)
    {
        if (invalid)
        {
            return;
        }

        if (!capturing)
        {
            if (!line.TrimStart().StartsWith('{'))
            {
                return;
            }

            capturing = true;
        }

        if (candidate.Length + line.Length + 1 > MAXIMUM_JSON_CHARACTERS)
        {
            invalid = true;
            candidate.Clear();
            return;
        }

        candidate.AppendLine(line);
        for (var index = 0; index < line.Length; index++)
        {
            var character = line[index];
            if (inString)
            {
                if (escaped)
                {
                    escaped = false;
                }
                else if (character == '\\')
                {
                    escaped = true;
                }
                else if (character == '"')
                {
                    inString = false;
                }

                continue;
            }

            if (character == '"')
            {
                inString = true;
            }
            else if (character is '{' or '[')
            {
                depth++;
            }
            else if (character is '}' or ']')
            {
                depth--;
                if (depth == 0)
                {
                    if (!string.IsNullOrWhiteSpace(line[(index + 1)..]))
                    {
                        invalid = true;
                        return;
                    }

                    documents.Add(candidate.ToString());
                    candidate.Clear();
                    capturing = false;
                    return;
                }
            }
        }
    }

    internal SampleImportOutput Parse(string projectRoot)
    {
        if (invalid || capturing || documents.Count != 1)
        {
            throw new InvalidDataException("脚本没有返回唯一且完整的样本登记 JSON，请查看日志并重试确认。");
        }

        try
        {
            using var document = JsonDocument.Parse(documents[0]);
            var root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object ||
                root.EnumerateObject().Select(property => property.Name).Distinct(StringComparer.OrdinalIgnoreCase).Count() !=
                root.EnumerateObject().Count())
            {
                throw new InvalidDataException("登记结果 JSON 含有重复或无效的字段。");
            }

            var status = RequiredString(root, "status") switch
            {
                "registered" => "Registered",
                "revised" => "Revised",
                "unchanged" => "Unchanged",
                _ => throw new InvalidDataException("脚本未返回 registered、revised 或 unchanged 登记状态。")
            };
            var video = ResultPath(projectRoot, RequiredString(root, "video_path"));
            var ass = ResultPath(projectRoot, RequiredString(root, "ass_path"));
            if (!SampleFileSelection.IsMedia(video) ||
                !string.Equals(Path.GetExtension(ass), ".ass", StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException("登记结果的媒体或 ASS 路径格式不正确。");
            }

            return new(status, video, ass, OptionalNumber(root, "audio_stream_index"),
                OptionalNumber(root, "pending_events") ?? 0, OptionalNumber(root, "supervised_recovered_event_count"));
        }
        catch (JsonException exception)
        {
            throw new InvalidDataException("脚本返回的登记结果不是合法 JSON。", exception);
        }
    }

    private static int? OptionalNumber(JsonElement root, string key)
    {
        if (!root.TryGetProperty(key, out var value) || value.ValueKind == JsonValueKind.Null)
        {
            return null;
        }
        if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out var count) || count < 0)
        {
            throw new InvalidDataException($"登记结果中的 {key} 必须为非负整数。");
        }
        return count;
    }

    private static string RequiredString(JsonElement root, string name)
    {
        if (!root.TryGetProperty(name, out var value) || value.ValueKind != JsonValueKind.String ||
            string.IsNullOrWhiteSpace(value.GetString()))
        {
            throw new InvalidDataException($"登记结果缺少有效的 {name} 字段。");
        }

        return value.GetString()!;
    }

    private static string ResultPath(string projectRoot, string relative)
    {
        if (Path.IsPathRooted(relative) || relative.Split('/', '\\').Any(part => part is ".." or "."))
        {
            throw new InvalidDataException("登记结果必须使用项目内的相对路径。");
        }

        var path = Path.GetFullPath(relative.Replace('/', Path.DirectorySeparatorChar), projectRoot);
        var difference = Path.GetRelativePath(projectRoot, path);
        if (Path.IsPathRooted(difference) || difference == ".." || difference.StartsWith(".." + Path.DirectorySeparatorChar) ||
            !File.Exists(path))
        {
            throw new InvalidDataException("登记结果指向项目外或不存在的文件。");
        }

        return path;
    }
}
