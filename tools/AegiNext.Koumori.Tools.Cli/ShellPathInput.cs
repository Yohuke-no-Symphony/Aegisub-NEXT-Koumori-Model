using System.Text;

namespace AegiNext.Koumori.Tools.Cli;

/// <summary>按字面解析终端拖入路径的引号和转义，不展开变量、不执行表达式。</summary>
public static class ShellPathInput
{
    /// <summary>拆分 POSIX、PowerShell 和带引号 Windows 路径；未闭合引号会明确报错。</summary>
    public static IReadOnlyList<string> ParsePaths(string input)
    {
        var paths = new List<string>();
        var token = new StringBuilder();
        var quote = '\0';
        var started = false;
        var windows = false;
        for (var index = 0; index < input.Length; index++)
        {
            var character = input[index];
            if (quote == '\0' && char.IsWhiteSpace(character))
            {
                if (started)
                {
                    paths.Add(token.ToString());
                    token.Clear();
                    started = false;
                    windows = false;
                }
                continue;
            }
            started = true;
            if (character == quote)
            {
                if (quote == '\'' && index + 1 < input.Length && input[index + 1] == '\'')
                {
                    token.Append('\'');
                    index++;
                }
                else
                {
                    quote = '\0';
                }
                continue;
            }
            if (quote == '\0' && character is '\'' or '"')
            {
                quote = character;
                continue;
            }
            if (quote != '\'' && character == '`' && index + 1 < input.Length)
            {
                token.Append(input[++index]);
                continue;
            }
            if (token.Length == 0 && character == '\\' && index + 1 < input.Length && input[index + 1] == '\\')
            {
                windows = true;
            }
            if (!windows && quote != '\'' && character == '\\' && index + 1 < input.Length)
            {
                var next = input[index + 1];
                var escaped = quote == '"' ? next is '"' or '\\' or '$' or '`'
                    : char.IsWhiteSpace(next) || "'\"\\()[]{}$!&;#".Contains(next);
                if (escaped)
                {
                    token.Append(next);
                    index++;
                    continue;
                }
            }
            token.Append(character);
            if (token.Length == 2 && char.IsAsciiLetter(token[0]) && token[1] == ':')
            {
                windows = true;
            }
        }
        if (quote != '\0')
        {
            throw new ArgumentException("路径引号未闭合，请重新粘贴或使用文件选择器。");
        }
        if (started)
        {
            paths.Add(token.ToString());
        }
        return paths;
    }

    /// <summary>解析一个文件或目录，保留实际存在路径中的空格，并相对项目根解析相对路径。</summary>
    public static string ResolveSingle(string input, string baseDirectory)
    {
        var value = input.Trim();
        if (value.Length == 0)
        {
            throw new ArgumentException("路径不能为空。");
        }
        try
        {
            var direct = Path.GetFullPath(value, baseDirectory);
            if (File.Exists(direct) || Directory.Exists(direct))
            {
                return direct;
            }
        }
        catch (Exception error) when (error is ArgumentException or NotSupportedException)
        {
            // Windows may reject quoted drive paths before their shell quoting has been removed.
        }
        var paths = ParsePaths(value);
        if (paths.Count != 1 || string.IsNullOrWhiteSpace(paths[0]))
        {
            throw new ArgumentException("此字段需要一个路径；多文件请使用“选择配对”。");
        }
        return Path.GetFullPath(paths[0], baseDirectory);
    }
}
