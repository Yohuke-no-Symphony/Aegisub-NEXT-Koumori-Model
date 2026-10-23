using System.Text;
using System.Text.Json;

namespace Koumori.SampleImport.Core;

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
            if (!new[] { ".mp4", ".mkv", ".mov", ".m4v" }.Contains(Path.GetExtension(video), StringComparer.OrdinalIgnoreCase) ||
                !string.Equals(Path.GetExtension(ass), ".ass", StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException("登记结果的视频或 ASS 路径格式不正确。");
            }

            return new(status, video, ass);
        }
        catch (JsonException exception)
        {
            throw new InvalidDataException("脚本返回的登记结果不是合法 JSON。", exception);
        }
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
