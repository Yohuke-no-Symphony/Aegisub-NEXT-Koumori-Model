using System.Collections.ObjectModel;
using Terminal.Gui.App;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace AegiNext.Koumori.Tools.Cli;

internal static class TerminalViews
{
    internal static Button AddButton(View parent, string text, Pos x, Pos y, Action action)
    {
        var button = new Button { X = x, Y = y, Text = text, IsDefault = false };
        button.Accepting += (_, e) =>
        {
            e.Handled = true;
            action();
        };
        parent.Add(button);
        return button;
    }

    internal static void Browse<T>(IApplication app, string title, Func<CancellationToken, Task<IReadOnlyList<T>>> read,
        Func<T, string> format, Action<T>? open = null, bool firstIsSummary = false, bool choose = false)
    {
        using var window = new Window { Title = title };
        using var cancellation = new CancellationTokenSource();
        var status = new Label { HotKeySpecifier = new(0xffff), Text = "正在读取…", Width = Dim.Fill(), Height = 1 };
        var list = new ListView { Y = 1, Width = Dim.Fill(), Height = Dim.Fill(1) };
        window.Add(status, list);
        AddButton(window, "返回", 0, Pos.AnchorEnd(1), () => app.RequestStop(window));
        IReadOnlyList<T> rows = [];
        if (open is not null)
        {
            var button = AddButton(window, choose ? "选用" : "查看", 12, Pos.AnchorEnd(1), Open);
            button.Enabled = false;
            list.ValueChanged += (_, _) => button.Enabled = list.Value is >= 0;
            list.Accepting += (_, e) =>
            {
                e.Handled = true;
                Open();
            };
        }
        var operation = LoadAsync();
        try
        {
            app.Run(window);
        }
        finally
        {
            cancellation.Cancel();
            operation.GetAwaiter().GetResult();
        }

        void Open()
        {
            if (list.Value is >= 0 and int index && index < rows.Count)
            {
                open?.Invoke(rows[index]);
                if (choose)
                {
                    app.RequestStop(window);
                }
            }
        }

        async Task LoadAsync()
        {
            var token = cancellation.Token;
            try
            {
                var data = await read(token).ConfigureAwait(false);
                var items = new ObservableCollection<string>(data.Select(format));
                app.Invoke(() =>
                {
                    if (token.IsCancellationRequested)
                    {
                        return;
                    }
                    rows = data;
                    if (firstIsSummary && items.Count > 0)
                    {
                        status.Text = items[0];
                        items.RemoveAt(0);
                        rows = data.Skip(1).ToArray();
                    }
                    else
                    {
                        status.Text = items.Count == 0 ? "暂无记录。" : $"共 {items.Count} 条";
                    }
                    list.SetSource(items);
                    if (rows.Count > 0)
                    {
                        list.Value = 0;
                        list.SetFocus();
                    }
                });
            }
            catch (OperationCanceledException) when (token.IsCancellationRequested)
            {
            }
            catch (Exception error)
            {
                app.Invoke(() =>
                {
                    if (!token.IsCancellationRequested)
                    {
                        status.Text = error.Message;
                    }
                });
            }
        }
    }

    internal static void ShowRows(IApplication app, string title, Func<CancellationToken, Task<IReadOnlyList<string>>> load)
    {
        Browse(app, title, load, text => text, firstIsSummary: true);
    }
}
