using AegiNext.Koumori.Tools.Desktop.ViewModels;
using Avalonia.Controls;
using Avalonia.Threading;

namespace AegiNext.Koumori.Tools.Desktop;

public sealed partial class MainWindow : Window
{
    private readonly DispatcherTimer timer = new() { Interval = TimeSpan.FromSeconds(2) };

    public MainWindow()
    {
        InitializeComponent();
        timer.Tick += async (_, _) =>
        {
            if (DataContext is ShellViewModel vm)
            {
                await vm.RefreshJobsAsync();
            }
        };
        Opened += async (_, _) =>
        {
            if (DataContext is ShellViewModel vm)
            {
                timer.Start();
                await vm.RefreshCommand.ExecuteAsync(null);
            }
        };
        Closing += (_, args) =>
        {
            if (DataContext is ShellViewModel { IsBusy: true } vm)
            {
                args.Cancel = true;
                vm.ShowMessage("任务尚未结束。请等待完成或先停止任务，再关闭窗口。", true);
            }
        };
        Closed += (_, _) =>
        {
            timer.Stop();
            (DataContext as ShellViewModel)?.PlayPhraseCommand.Cancel();
            (DataContext as ShellViewModel)?.CancelMatching();
        };
    }
}
