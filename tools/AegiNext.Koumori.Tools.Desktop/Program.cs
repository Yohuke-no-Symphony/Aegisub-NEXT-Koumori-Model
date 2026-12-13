using Avalonia;
using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Desktop;

internal static class Program
{
    [STAThread]
    public static int Main(string[] args)
    {
        if (args is not ([] or ["--project", _]))
        {
            Console.Error.WriteLine("用法  AegiNext.Koumori.Tools.Desktop [--project <项目目录>]");
            return 2;
        }
        var root = SampleFileSelection.FindProjectRoot(args.Length == 0 ? null : args[1]);
        if (root is null)
        {
            Console.Error.WriteLine("找不到 Koumori 项目，请从项目根目录运行 tools.ps1。");
            return 2;
        }
        return AppBuilder.Configure<App>().UsePlatformDetect().WithInterFont().LogToTrace()
            .StartWithClassicDesktopLifetime([root]);
    }
}
