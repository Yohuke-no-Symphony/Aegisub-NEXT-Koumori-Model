using System.Collections.ObjectModel;
using System.Globalization;
using AegiNext.Koumori.Tools.Core;
using Terminal.Gui.App;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace AegiNext.Koumori.Tools.Cli;

internal sealed class PhraseTerminal : IDisposable
{
    private readonly Window window;
    private readonly IApplication app;
    private readonly PhraseService service;
    private readonly string version;
    private readonly TextField query = new() { X = 6, Width = Dim.Fill(51), Height = 1 };
    private readonly ListView list = new() { Y = 1, Width = Dim.Fill(), Height = Dim.Fill(12) };
    private readonly Label info = new() { Y = Pos.AnchorEnd(12), Width = Dim.Fill(), Height = 4, HotKeySpecifier = new(0xffff) };
    private readonly Label status = new() { Y = Pos.AnchorEnd(2), Width = Dim.Fill(), Height = 1, HotKeySpecifier = new(0xffff) };
    private readonly TextField start;
    private readonly TextField end;
    private readonly TextField time;
    private readonly TextField slot;
    private readonly Button toggle;
    private readonly Button mode;
    private readonly Button splitSelector;
    private readonly Button loop;
    private readonly Button suggestion;
    private readonly Button useSuggestion;
    private readonly Dictionary<string, Button> decisions = [];
    private readonly Button stop;
    private readonly List<View> inputs = [];
    private IReadOnlyList<PhraseCase> all = [];
    private PhraseCase[] rows = [];
    private bool pendingOnly = true;
    private bool blind;
    private bool validationOnly = true;
    private bool looping;
    private CancellationTokenSource? active;
    private Task? operation;
    private volatile bool disposed;

    private PhraseTerminal(IApplication app, string root, string version)
    {
        this.app = app;
        this.version = version;
        service = new(root);
        window = new() { Title = $"困难样本 · {version} · 时间单位为秒" };
        window.Add(new Label { Text = "搜索" }, query, list, status, info);
        inputs.AddRange([query, list]);
        inputs.Add(TerminalViews.AddButton(window, "筛选", Pos.AnchorEnd(50), 0, Filter));
        toggle = TerminalViews.AddButton(window, "显示全部", Pos.AnchorEnd(41), 0, Toggle);
        mode = TerminalViews.AddButton(window, "独立盲标", Pos.AnchorEnd(27), 0, SwitchMode);
        inputs.AddRange([toggle, mode]);
        inputs.Add(TerminalViews.AddButton(window, "重新读取", Pos.AnchorEnd(14), 0, Reload));
        start = Field("开始", 0);
        end = Field("结束", 19);
        time = Field("断点", 38);
        slot = Field("声部", 57);
        var buttons = new[] { ("起−10", "start-"), ("起+10", "start+"), ("终−10", "end-"), ("终+10", "end+") };
        var x = 0;
        foreach (var (text, direction) in buttons)
        {
            inputs.Add(TerminalViews.AddButton(window, text, x, Pos.AnchorEnd(7), () => Nudge(direction)));
            x += 10;
        }
        window.Add(new Label { X = 41, Y = Pos.AnchorEnd(7), Text = "ms" });
        useSuggestion = TerminalViews.AddButton(window, "填入建议", 46, Pos.AnchorEnd(7), UseSuggestion);
        inputs.Add(TerminalViews.AddButton(window, "A原轴", 0, Pos.AnchorEnd(6), () => Play("original")));
        suggestion = TerminalViews.AddButton(window, "B建议", 10, Pos.AnchorEnd(6), () => Play("suggestion"));
        inputs.Add(TerminalViews.AddButton(window, "区间", 20, Pos.AnchorEnd(6), () => Play("clip")));
        inputs.Add(TerminalViews.AddButton(window, "前后1秒", 29, Pos.AnchorEnd(6), () => Play("context")));
        loop = TerminalViews.AddButton(window, "循环关", 41, Pos.AnchorEnd(6), ToggleLoop);
        inputs.AddRange([useSuggestion, suggestion, loop]);
        stop = TerminalViews.AddButton(window, "停止", 53, Pos.AnchorEnd(6), () => active?.Cancel());
        x = 0;
        foreach (var decision in new[] { "acoustic", "start", "end", "split", "join", "overlap", "ignore" })
        {
            var button = TerminalViews.AddButton(window, PhraseLabels.Decision(decision), x, Pos.AnchorEnd(4), () => Save(decision));
            decisions.Add(decision, button);
            inputs.Add(button);
            x += decision switch
            {
                "acoustic" => 13,
                "start" or "end" => 11,
                _ => 9
            };
        }
        splitSelector = TerminalViews.AddButton(window, "看训练集", 35, Pos.AnchorEnd(4), SwitchSplit);
        inputs.Add(splitSelector);
        TerminalViews.AddButton(window, "返回", 0, Pos.AnchorEnd(1), () => app.RequestStop(window));
        list.ValueChanged += (_, _) => Select();
        query.Accepting += (_, args) =>
        {
            args.Handled = true;
            Filter();
        };
        window.Accepting += (_, args) => args.Handled = true;
    }

    private PhraseCase? Selected => list.Value is { } index && index >= 0 && index < rows.Length ? rows[index] : null;

    internal static void Open(IApplication app, string root)
    {
        TerminalViews.Browse(app, "选择已准备版本", async token =>
            (await new TrainingWorkspace(root).ReadAsync(token).ConfigureAwait(false)).Prepared, item => item, version =>
        {
            using var terminal = new PhraseTerminal(app, root, version);
            terminal.Reload();
            app.Run(terminal.window);
        });
    }

    /// <summary>Stops any pending process before returning to the workspace.</summary>
    public void Dispose()
    {
        disposed = true;
        active?.Cancel();
        operation?.GetAwaiter().GetResult();
        active?.Dispose();
        window.Dispose();
    }

    private TextField Field(string name, int x)
    {
        var input = new TextField { X = x + 5, Y = Pos.AnchorEnd(8), Width = 13, Height = 1 };
        window.Add(new Label { Text = name, Y = Pos.AnchorEnd(8), X = x }, input);
        inputs.Add(input);
        return input;
    }

    private void Toggle()
    {
        pendingOnly = !pendingOnly;
        toggle.Text = pendingOnly ? "显示全部" : "只看待核";
        Filter();
    }

    private void SwitchMode()
    {
        blind = !blind;
        mode.Text = blind ? "回到复核" : "独立盲标";
        query.Text = "";
        validationOnly = true;
        all = [];
        Filter();
        Reload();
    }

    private void SwitchSplit()
    {
        validationOnly = !validationOnly;
        Filter();
    }

    private void ToggleLoop()
    {
        looping = !looping;
        loop.Text = looping ? "循环开" : "循环关";
    }

    private void SetEdges(PhraseInterval? edges)
    {
        if (edges is not null)
        {
            start.Text = edges.Start.ToString("0.######", CultureInfo.InvariantCulture);
            end.Text = edges.End.ToString("0.######", CultureInfo.InvariantCulture);
        }
    }

    private void Nudge(string direction)
    {
        try
        {
            SetEdges(Selected?.Nudge(PhraseOptions.Seconds(start.Text), PhraseOptions.Seconds(end.Text), direction));
        }
        catch (ArgumentException exception)
        {
            status.Text = exception.Message;
        }
    }

    private void UseSuggestion()
    {
        try
        {
            var proposal = Selected?.Suggestion(PhraseOptions.Seconds(start.Text), PhraseOptions.Seconds(end.Text));
            if (proposal is null)
            {
                status.Text = "建议端点与当前区间冲突，请核对起止时间。";
                return;
            }
            SetEdges(proposal);
        }
        catch (ArgumentException exception)
        {
            status.Text = exception.Message;
        }
    }

    private void Filter()
    {
        var selected = Selected?.Id;
        var oldIndex = Math.Max(0, list.Value ?? 0);
        rows = all.Where(item => !blind || item.Split == (validationOnly ? "validation" : "train"))
            .Where(PhraseLabels.Filter(query.Text, pendingOnly)).ToArray();
        list.SetSource(new ObservableCollection<string>(rows.Select(item => $"{PhraseLabels.Description(item)}  "
            + $"{item.Start:0.###} – {item.End:0.###}  {PhraseLabels.Decision(item.Decision)}  {item.Project}")));
        if (rows.Length > 0)
        {
            var index = Array.FindIndex(rows, item => item.Id == selected);
            list.Value = index >= 0 ? index : Math.Min(oldIndex, rows.Length - 1);
            list.SetFocus();
        }
        Select();
        status.Text = $"待复核 {all.Count(item => item.Decision is null)}  ·  显示 {rows.Length} / {all.Count}";
    }

    private void Select()
    {
        var item = Selected;
        var culture = CultureInfo.InvariantCulture;
        start.Text = item?.Start.ToString("0.######", culture) ?? "";
        end.Text = item?.End.ToString("0.######", culture) ?? "";
        time.Text = item?.Time.ToString("0.######", culture) ?? "";
        slot.Text = item?.Slot.ToString(culture) ?? "";
        UpdateButtons();
        if (item is null)
        {
            info.Text = "暂无匹配的样本";
            return;
        }
        var original = item.Original();
        info.Text = $"声部 0–{item.Slots - 1}  ·  {PhraseLabels.Progress(item)}\n"
            + $"{(blind ? "盲标窗口" : "A 原轴")}  {original.Start:0.###} – {original.End:0.###}";
        if (!blind)
        {
            if (item.Suggestion() is { } span)
            {
                info.Text += $"    B 建议  {span.Start:0.###} – {span.End:0.###}";
            }
            info.Text += $"\n{PhraseLabels.Details(item)}\n预测  "
                + string.Join(" / ", item.Predicted.Select(entry => $"{entry.Start:0.###} – {entry.End:0.###}"));
        }
    }

    private void UpdateButtons()
    {
        var item = Selected;
        useSuggestion.Visible = suggestion.Visible = !blind;
        useSuggestion.Enabled = suggestion.Enabled = active is null && item?.Suggestion() is not null;
        decisions["split"].Visible = decisions["join"].Visible = !blind;
        splitSelector.Visible = blind;
        splitSelector.Text = validationOnly ? "看训练集" : "看验证集";
        decisions["ignore"].Text = blind && item?.Decision is null ? "完成本窗" : "忽略";
        foreach (var button in decisions.Values)
        {
            button.Enabled = active is null && item is not null;
        }
    }

    private void Reload()
    {
        Run("正在读取样本…", async token => await service.ListAsync(version, token, blind).ConfigureAwait(false));
    }

    private void Save(string decision)
    {
        if (Selected is { } item)
        {
            Run("正在保存复核…", async token =>
            {
                var change = PhraseOptions.CreateReview(item.Id, item.Revision, decision, start.Text, end.Text, time.Text, slot.Text);
                var review = item.Review(decision, change.Start, change.End, change.Time, change.Slot);
                return await service.ReviewAsync(version, review, token, blind).ConfigureAwait(false);
            });
        }
    }

    private void Play(string source)
    {
        if (Selected is { } item)
        {
            Run("正在试听…", async token =>
            {
                var span = source switch
                {
                    "original" => item.Original(),
                    "suggestion" => item.Suggestion() ?? throw new ArgumentException("当前没有可试听的建议。"),
                    _ => new PhraseInterval(PhraseOptions.Seconds(start.Text), PhraseOptions.Seconds(end.Text))
                };
                await PhraseAudio.PlayAsync(item, span.Start, span.End, source == "context", token, looping).ConfigureAwait(false);
                return null;
            });
        }
    }

    private void Run(string message, Func<CancellationToken, Task<PhraseQueue?>> action)
    {
        if (active is not null)
        {
            return;
        }
        active = new();
        status.Text = message;
        SetBusy(true);
        operation = ObserveAsync(action, active.Token);
    }

    private async Task ObserveAsync(Func<CancellationToken, Task<PhraseQueue?>> action, CancellationToken token)
    {
        PhraseQueue? queue = null;
        var message = "试听已结束";
        try
        {
            queue = await action(token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
            message = "已停止";
        }
        catch (Exception exception)
        {
            message = exception.Message;
        }
        if (disposed)
        {
            return;
        }
        app.Invoke(() =>
        {
            if (disposed)
            {
                return;
            }
            active?.Dispose();
            active = null;
            SetBusy(false);
            status.Text = message;
            if (queue is not null)
            {
                all = queue.Cases;
                Filter();
            }
        });
    }

    private void SetBusy(bool busy)
    {
        stop.Enabled = busy;
        foreach (var input in inputs)
        {
            input.Enabled = !busy;
        }
        UpdateButtons();
    }
}
