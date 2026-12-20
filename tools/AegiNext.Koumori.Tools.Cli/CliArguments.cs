using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Cli;

internal sealed record CliArguments(
    CliMode Mode,
    string ProjectRoot,
    WorkflowRequest? Request = null,
    SampleImportArguments? Import = null,
    string Identifier = "",
    int Lines = 200,
    PhraseReview? Review = null,
    bool Blind = false)
{
    internal static CliArguments Parse(IReadOnlyList<string> args)
    {
        var input = new List<string>();
        string? project = null;
        for (var index = 0; index < args.Count; index++)
        {
            if (args[index] == "--")
            {
                input.AddRange(args.Skip(index));
                break;
            }
            if (args[index] is "-h" or "--help")
            {
                return new(CliMode.Help, "");
            }
            if (args[index] == "--project")
            {
                if (project != null)
                {
                    throw new ArgumentException("--project 只能指定一次。");
                }
                project = ShellPathInput.ResolveSingle(RequireValue(args, ++index), Environment.CurrentDirectory);
            }
            else
            {
                input.Add(args[index]);
            }
        }
        project ??= SampleFileSelection.FindProjectRoot() ?? Environment.CurrentDirectory;
        if (input.Count == 0)
        {
            return new(CliMode.Terminal, project);
        }
        var command = input[0].ToLowerInvariant();
        if (command is "import" or "import-form" || command.StartsWith('-') || Path.HasExtension(command))
        {
            var prefill = SampleImportArguments.Parse(command is "import" or "import-form" ? input[1..] : input);
            return new(command == "import" ? CliMode.Import : CliMode.ImportForm, project,
                Import: prefill with { ProjectRoot = project });
        }
        if (command == "preview")
        {
            if (input.Count is not (3 or 5) || input.Where((_, i) => i % 2 == 1)
                .Any(option => option is not ("--ass" or "--mapping-profile")))
            {
                throw new ArgumentException("映射预览需要 --ass <已校 ASS>，可指定 --mapping-profile <模板>。");
            }
            var preview = SampleImportArguments.Parse(input[1..]);
            if (preview.AssPath is null)
            {
                throw new ArgumentException("请指定 --ass <已校 ASS>。");
            }
            return new(CliMode.Preview, project, Import: preview);
        }
        var workflow = WorkflowOptions.Stages.TryGetValue(command, out var stage);
        if (workflow || command is "phrase-list" or "phrase-review")
        {
            var options = new Dictionary<string, string>();
            for (var i = 1; i < input.Count; i++)
            {
                var name = input[i];
                var value = !workflow && name == "--blind" ? "true" : RequireValue(input, ++i);
                if (!options.TryAdd(name, value))
                {
                    throw new ArgumentException($"参数 {name} 只能指定一次。");
                }
            }
            return workflow
                ? new(CliMode.Workflow, project, WorkflowOptions.Create(stage, options))
                : PhraseOptions.Parse(command, project, options);
        }
        return input.Count switch
        {
            1 when command == "jobs" => new(CliMode.Jobs, project),
            1 when command == "profiles" => new(CliMode.Profiles, project),
            3 when command == "profiles" && input[1] == "--ass" => new(CliMode.Profiles, project,
                Import: new() { AssPath = RequireValue(input, 2) }),
            1 when command == "workspace" => new(CliMode.Workspace, project),
            2 when command == "report" => new(CliMode.Report, project, Identifier: RequireValue(input, 1)),
            2 when command == "run-report" => new(CliMode.RunReport, project, Identifier: RequireValue(input, 1)),
            2 when command == "cancel" => new(CliMode.Cancel, project, Identifier: RequireValue(input, 1)),
            2 when command == "logs" => new(CliMode.Logs, project, Identifier: RequireValue(input, 1)),
            4 when command == "logs" && input[2] == "--lines" => new(CliMode.Logs, project,
                Identifier: RequireValue(input, 1), Lines: WorkflowOptions.Positive("--lines", input[3])),
            _ => throw new ArgumentException($"无效命令或参数 {command}，请使用 --help 查看用法。")
        };
    }

    private static string RequireValue(IReadOnlyList<string> args, int index)
    {
        if (index >= args.Count || string.IsNullOrWhiteSpace(args[index]) || args[index].StartsWith("--", StringComparison.Ordinal))
        {
            throw new ArgumentException($"{args[index - 1]} 后需要提供值。");
        }
        return args[index];
    }
}
