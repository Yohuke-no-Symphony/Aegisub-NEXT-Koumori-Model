using AegiNext.Koumori.Tools.Desktop;
using Avalonia;
using Avalonia.Headless;

[assembly: AvaloniaTestApplication(typeof(AegiNext.Koumori.Tools.Tests.Desktop.UiTestAppBuilder))]

namespace AegiNext.Koumori.Tools.Tests.Desktop;

public static class UiTestAppBuilder
{
    public static AppBuilder BuildAvaloniaApp()
    {
        return AppBuilder.Configure<App>().UseSkia().UseHeadless(new() { UseHeadlessDrawing = false });
    }
}
