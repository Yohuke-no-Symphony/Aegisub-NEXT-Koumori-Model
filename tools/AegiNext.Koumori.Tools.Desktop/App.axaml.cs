using AegiNext.Koumori.Tools.Desktop.ViewModels;
using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Markup.Xaml;

namespace AegiNext.Koumori.Tools.Desktop;

public sealed partial class App : Application
{
    public override void Initialize()
    {
        AvaloniaXamlLoader.Load(this);
    }

    public override void OnFrameworkInitializationCompleted()
    {
        if (ApplicationLifetime is IClassicDesktopStyleApplicationLifetime { Args: [var root] } desktop)
        {
            desktop.MainWindow = new MainWindow { DataContext = new ShellViewModel(root) };
        }
        base.OnFrameworkInitializationCompleted();
    }
}
