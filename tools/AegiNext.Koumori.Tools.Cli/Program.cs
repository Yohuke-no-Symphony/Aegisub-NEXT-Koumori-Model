using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;
using AegiNext.Koumori.Tools.Core;
using Terminal.Gui.App;

namespace AegiNext.Koumori.Tools.Cli;

/// <summary>启动训练管理终端、导入表单或非交互命令。</summary>
public static class Program
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        Converters = { new JsonStringEnumConverter() }
    };

    /// <summary>交互表单只在终端运行，非交互命令的日志与结果分别写入标准错误和标准输出。</summary>
    public static async Task<int> Main(string[] args)
    {
        Console.OutputEncoding = new UTF8Encoding(false);
        try
        {
            var arguments = CliArguments.Parse(args);
            if (arguments.Mode == CliMode.Help)
            {
                PrintHelp();
                return 0;
            }
            if (arguments.Mode is CliMode.Terminal or CliMode.ImportForm)
            {
                return RunTerminal(arguments);
            }
            using var cancellation = new ConsoleCancellation();
            return await ExecuteAsync(arguments, Console.Out, Console.Error, cancellation.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return 130;
        }
        catch (Exception error) when (error is ArgumentException or IOException or NotSupportedException
            or InvalidOperationException or InvalidDataException or UnauthorizedAccessException or JsonException or System.ComponentModel.Win32Exception)
        {
            Console.Error.WriteLine(error.Message);
            return error is ArgumentException ? 2 : 1;
        }
    }

    private static int RunTerminal(CliArguments arguments)
    {
        if (Console.IsInputRedirected || Console.IsOutputRedirected)
        {
            Console.Error.WriteLine("此命令需要交互终端，请指定子命令或使用 --help 查看用法。");
            return 2;
        }
        Console.InputEncoding = new UTF8Encoding(false);
        using var app = Application.Create();
        app.Init();
        if (arguments.Import is not null)
        {
            using var import = new SampleImportTerminal(app, new PowerShellSampleImportService(), new(arguments.Import));
            import.Run();
        }
        else
        {
            using var manager = new TrainingTerminal(app, arguments.ProjectRoot);
            manager.Run();
        }
        return 0;
    }

    internal static async Task<int> ExecuteAsync(CliArguments command, TextWriter output, TextWriter errors,
        CancellationToken token)
    {
        var root = command.ProjectRoot;
        var progress = new CliProgress(errors);
        switch (command.Mode)
        {
            case CliMode.Import:
                var request = new SampleImportForm(command.Import!).CreateRequest();
                var result = await new PowerShellSampleImportService().ImportAsync(request, progress, token)
                    .ConfigureAwait(false);
                WriteJson(result);
                return ExitCode(result.Succeeded, result.Cancelled, result.ExitCode);
            case CliMode.Workspace:
                WriteJson(await new TrainingWorkspace(root).ReadAsync(token).ConfigureAwait(false));
                return 0;
            case CliMode.Report:
                WriteJson(await new TrainingWorkspace(root).ReadAnalysisAsync(command.Identifier, token).ConfigureAwait(false));
                return 0;
            case CliMode.RunReport:
                WriteJson(await new TrainingWorkspace(root).ReadRunAsync(command.Identifier, token).ConfigureAwait(false));
                return 0;
            case CliMode.Profiles:
                var inspection = await new MappingService(root).InspectAsync(command.Import?.AssPath,
                    cancellationToken: token).ConfigureAwait(false);
                WriteJson(new { inspection.Profiles, inspection.SelectedPath, inspection.Selection, inspection.Warnings });
                return 0;
            case CliMode.Preview:
                WriteJson(await new MappingService(root).PreviewAsync(command.Import!.AssPath!,
                    command.Import.MappingProfile, token).ConfigureAwait(false));
                return 0;
            case CliMode.PhraseList:
            case CliMode.PhraseReview:
                var service = new PhraseService(root);
                WriteJson(command.Review is { } review
                    ? await service.ReviewAsync(command.Identifier, review, token, command.Blind).ConfigureAwait(false)
                    : await service.ListAsync(command.Identifier, token, command.Blind).ConfigureAwait(false));
                return 0;
            case CliMode.Workflow:
                var job = await new WorkflowManager(root).RunAsync(command.Request!, progress, token).ConfigureAwait(false);
                WriteJson(job);
                return ExitCode(job.State == JobState.Succeeded, job.State == JobState.Cancelled, job.ExitCode);
            case CliMode.Jobs:
                WriteJson(new WorkflowManager(root).ListJobs());
                return 0;
            case CliMode.Logs:
                output.WriteLine(new WorkflowManager(root).ReadLog(command.Identifier, command.Lines));
                return 0;
            case CliMode.Cancel:
                var requested = new WorkflowManager(root).Cancel(command.Identifier);
                WriteJson(new { id = command.Identifier, requested });
                return requested ? 0 : 1;
            default:
                throw new ArgumentException("请指定非交互命令。");
        }

        void WriteJson<T>(T value)
        {
            output.WriteLine(JsonSerializer.Serialize(value, JsonOptions));
        }
    }

    private static int ExitCode(bool success, bool cancelled, int? exitCode)
    {
        if (cancelled)
        {
            return 130;
        }
        if (success)
        {
            return 0;
        }
        return exitCode is > 0 ? exitCode.Value : 1;
    }

    private static void PrintHelp()
    {
        Console.WriteLine("""
            AegiNext Koumori 训练管理
            AegiNext.Koumori.Tools.Cli [--project <项目根>] [命令] [选项]

            不带命令进入 Terminal.Gui 终端。导入表单预填后需手动确认。
              workspace                         查看样本、模型与已有版本
              report <version>                  查看分析报告
              run-report <version>              查看训练结果
              profiles [--ass <已校 ASS>]         列出本机及项目模板，检查命中和自动选择
              preview --ass <已校 ASS> [--mapping-profile <JSON 文件>]
                                                预览样式映射，不登记样本
              jobs | logs <id> [--lines 200] | cancel <id>
              status                            检查工作流环境
              export --version <名称> [--source-media <登记路径或 SHA256>]
                                                按类别导出试听分段，省略媒体时导出整库
              analyze | prepare | context | train-context
                                                上述阶段均需 --version <名称>
              check-baseline --version <已准备特征版本>
                                                仅审计已登记基准和样本，不训练
              refine --version <已准备特征版本> [--device auto] [--context-epochs 12]
                                                从 data/generation.json 登记的基准增量训练
                                                复用同版本上下文，输出 <版本>-generation，不安装
              train --version <名称>            从头训练声学模型
              phrase-analyze --version <已准备版本>  从同版本上下文筛出困难样本
              phrase-list --version <已准备版本> [--blind]     可独立盲标训练集和验证集
              phrase-review --version <已准备版本> [--blind] --case-id <ID> --revision <修订号>
                  --decision acoustic|start|end|split|join|overlap|ignore
                  --start <秒> --end <秒> --time <断点秒> --slot <声部编号，从 0 开始>
                                                盲标不支持 split、join
              boundary-audit --version <已准备版本>       检查标注、覆盖和来源
              boundary-train --version <已准备版本> [--device auto|cpu|mps|cuda]   运行边界实验，不安装
              boundary-evaluate --version <已准备版本> [--trial <实验编号>]   默认评测最近完成的一次实验
              rank-train --version <已准备版本> [--device auto|cpu|mps|cuda]   训练短句候选排序模型，不安装
              rank-evaluate --version <已准备版本> [--trial <实验编号>]   默认评测最近完成的排序实验
              vocal-train --version <已准备版本> [--device auto|cpu|mps|cuda] [--trial <排序实验编号>]
                                                重建并冻结所选排序实验的 R2，训练声学起止模型，不安装
                                                省略编号时使用最近完成的排序实验
              vocal-evaluate --version <已准备版本> [--trial <声学实验编号>]
                                                默认评测最近完成的声学起止实验
              pair-train --version <已准备版本> [--device cpu|auto|mps|cuda] [--trial <声学实验编号>]
                                                重建排序和声学起止模型，训练成对换气判断，默认使用 cpu
                                                省略编号时使用最近完成的声学起止实验
              pair-evaluate --version <已准备版本> [--trial <换气实验编号>]
                                                默认评测最近完成的成对换气实验
              repair-train --version <已准备版本> [--device cpu|auto|mps|cuda] [--trial <换气实验编号>]
                                                使用换气实验冻结的 A0 和听辨快照训练断句修复模型，默认使用 cpu
                                                省略编号时使用最近完成的换气实验
              repair-evaluate --version <已准备版本> [--trial <修复实验编号>]
                                                默认评测最近完成的断句修复实验
              release-train --version <已准备版本> [--device cpu|auto|mps|cuda] [--trial <断句修复实验编号>]
                                                使用断句修复实验训练收声模型，默认使用 cpu
                                                省略编号时使用最近完成的断句修复实验
              release-evaluate --version <已准备版本> [--trial <收声实验编号>]
                                                默认评测最近完成的收声实验
              dual-train --version <已准备版本> [--device cpu|auto|mps|cuda] [--trial <收声实验编号>]
                                                对照实际发声时间与字幕显示时间训练双时间模型，默认使用 cpu
                                                省略编号时使用最近完成的收声实验
              dual-evaluate --version <已准备版本> [--trial <双时间实验编号>]
                                                默认评测最近完成的双时间实验
              internal-train --version <已准备版本> [--device cpu|auto|mps|cuda] [--trial <双时间实验编号>]
                                                依次执行三轮句内断句训练并回放结果，默认使用 cpu
                                                省略编号时使用最近完成的双时间实验
              internal-evaluate --version <已准备版本> [--trial <句内断句实验编号>]
                                                默认评测最近完成的句内断句实验
              phrase-train --version <已准备版本> [--device auto|cpu|mps|cuda]
                  [--previous-context <旧版上下文目录> --feedback-manifest <历史复核 JSON>]
                                                省略时读取可选的 data/phrase-feedback.json
                                                使用复核结果训练短句实验模型，不安装
              build --version <名称>            从头执行全流程训练
              import-form [媒体 ASS] [选项]     打开导入表单
              import [媒体 ASS] [选项]          直接导入已校样本

            训练选项
              train / build     --epochs 80 --patience 10 --seeds 17,29,43
              train-context     --base-version <基础版本>
              context / build   --encoder-package <编码器目录>
              train-context / build   --context-epochs 12
              train / train-context / build   --device auto|cpu|mps|cuda --batch-size 8

            导入选项
              --media <媒体> 或 --video <媒体>，配合 --ass <已校 ASS> --title <标题>
              --domain unknown|speech|singing|mixed
              --fully-checked 或 --checked-ranges <JSON 文件>
              --audio-stream-index <非负整数> --mapping-profile <JSON 文件>
              --use-selected-media --replace-ass --powershell <pwsh 路径>
            """);
    }
}
