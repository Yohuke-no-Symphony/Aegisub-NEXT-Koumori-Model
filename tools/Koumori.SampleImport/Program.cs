using System.Text;
using Koumori.SampleImport.Core;
using Terminal.Gui.App;

namespace Koumori.SampleImport;

/// <summary>启动交互终端表单，在重定向环境中仅输出帮助。</summary>
public static class Program
{
    /// <summary>解析字面预填参数，运行终端并在任何退出路径中恢复终端资源。</summary>
    public static int Main(string[] args)
    {
        Console.OutputEncoding = new UTF8Encoding(false);
        try
        {
            var arguments = SampleImportArguments.Parse(args);
            if (arguments.ShowHelp)
            {
                PrintHelp();
                return 0;
            }
            if (Console.IsInputRedirected || Console.IsOutputRedirected)
            {
                Console.Error.WriteLine("终端表单需要交互输入与输出；不能在重定向环境中启动。");
                PrintHelp();
                return 2;
            }
            Console.InputEncoding = new UTF8Encoding(false);
            var form = new SampleImportForm(arguments);
            using var app = Application.Create();
            app.Init();
            using var terminal = new SampleImportTerminal(app, new PowerShellSampleImportService(), form);
            terminal.Run();
            return 0;
        }
        catch (Exception error) when (error is ArgumentException or IOException or NotSupportedException)
        {
            Console.Error.WriteLine(error.Message);
            return 2;
        }
    }

    private static void PrintHelp()
    {
        Console.WriteLine("Koumori 样本导入 · Terminal.Gui");
        Console.WriteLine("用法：koumori-sample-import [--project <项目根>] [视频 ASS] [预填选项]");
        Console.WriteLine("  --video <视频> --ass <已校ASS> --title <标题>");
        Console.WriteLine("  --domain unknown|speech|singing|mixed");
        Console.WriteLine("  --fully-checked 或 --checked-ranges <JSON文件>（默认未声明）");
        Console.WriteLine("  --replace-ass  --powershell <pwsh路径>  --help");
        Console.WriteLine("参数只预填表单；导入需要点击按钮。非交互批处理请用 scripts/koumori.ps1 AddSample。");
    }
}
