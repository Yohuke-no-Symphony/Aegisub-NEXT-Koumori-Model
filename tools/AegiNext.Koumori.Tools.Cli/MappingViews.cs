using AegiNext.Koumori.Tools.Core;
using Terminal.Gui.App;
using Terminal.Gui.ViewBase;
using Terminal.Gui.Views;

namespace AegiNext.Koumori.Tools.Cli;

internal sealed class MappingViews(IApplication app, TextField project, TextField ass, TextField mapping) : IDisposable
{
    private readonly CancellationTokenSource lifetime = new();
    private (string Root, string Subtitle, string Template)? inspected;
    private Task? update;
    private object? timer;
    private bool ambiguous;

    private (string Root, string Subtitle, string Template) Fields => (project.Text, ass.Text, mapping.Text);

    internal Label Banner { get; } = new() { HotKeySpecifier = new(0xffff), Width = Dim.Fill(), Height = 1 };
    internal bool RequiresChoice => ambiguous && inspected == Fields;

    internal void Start()
    {
        Refresh();
        timer = app.AddTimeout(TimeSpan.FromMilliseconds(300), () =>
        {
            Refresh();
            return !lifetime.IsCancellationRequested;
        });
    }

    /// <summary>停止刷新并等待未完成的模板检查退出。</summary>
    public void Dispose()
    {
        if (timer is not null)
        {
            app.RemoveTimeout(timer);
        }
        lifetime.Cancel();
        update?.GetAwaiter().GetResult();
        lifetime.Dispose();
    }

    internal void Choose()
    {
        TerminalViews.Browse<MappingOption?>(app, "映射模板 · Enter 选用", async token =>
        {
            var result = await InspectAsync(true, token).ConfigureAwait(false);
            return [null, .. result.Profiles];
        }, option => option is null ? "自动选择（清除手动指定）" : Option(option),
            option => mapping.Text = option?.Path ?? "", choose: true);
        inspected = null;
        Refresh();
    }

    internal void Preview()
    {
        TerminalViews.ShowRows(app, "映射预览", async token =>
        {
            var result = await InspectAsync(false, token).ConfigureAwait(false);
            return [Summary(result), .. result.Warnings, .. result.Rows.Select(row =>
                $"{row.Count} 条  {row.Style} / {row.Actor} / {row.Effect}  {row.Status}  " +
                $"{row.Suggestion.Role}  {row.Suggestion.Language}  {row.Suggestion.Domain}  " +
                $"{row.Suggestion.Usage}  {(row.UnpairedTranslations > 0 ? $"待配对译文 {row.UnpairedTranslations} 行  " : "")}{row.Example}")];
        });
    }

    internal static string Summary(MappingInspection result)
    {
        var selection = result.Selection switch
        {
            "manual" => "手动指定",
            "snapshot" => "登记快照",
            "auto" => "自动选择",
            "ambiguous" => "模板匹配有歧义，请从目录手动指定或选择外部 JSON。",
            _ => "无匹配模板，沿用默认样式规则。"
        };
        var option = result.Profiles.FirstOrDefault(item => item.Path == result.SelectedPath);
        var selected = option is null ? Path.GetFileName(result.SelectedPath) : $"{option.Name}  {option.Matched}/{option.Total}";
        var warning = result.Warnings.Count > 0 ? $"  {result.Warnings.Count} 条警告，见预览" : "";
        return $"{selection}  {selected}{warning}".Trim();
    }

    internal static string Option(MappingOption option)
    {
        var source = option.Source switch
        {
            "local" => "本机",
            "project" => "项目",
            "snapshot" => "快照",
            "manual" => "手动",
            _ => option.Source
        };
        var hits = option.Total > 0 ? $"  {option.Matched}/{option.Total}" : "";
        return $"[{source}]  {option.Name}{hits}  {option.Path}";
    }

    private Task<MappingInspection> InspectAsync(bool catalog, CancellationToken token)
    {
        var root = ShellPathInput.ResolveSingle(project.Text, Environment.CurrentDirectory);
        var subtitle = catalog && string.IsNullOrWhiteSpace(ass.Text)
            ? null : ShellPathInput.ResolveSingle(ass.Text, root);
        var template = catalog || string.IsNullOrWhiteSpace(mapping.Text)
            ? null : ShellPathInput.ResolveSingle(mapping.Text, root);
        return new MappingService(root).InspectAsync(subtitle, template, token);
    }

    private void Refresh()
    {
        var current = Fields;
        if (inspected == current || update is { IsCompleted: false })
        {
            return;
        }
        inspected = current;
        ambiguous = false;
        if (string.IsNullOrWhiteSpace(current.Subtitle))
        {
            Banner.Text = "选择 ASS 后自动匹配模板，也可从目录或外部 JSON 手动指定。";
            return;
        }
        Banner.Text = "正在检查映射模板…";
        update = UpdateAsync(current, lifetime.Token);
    }

    private async Task UpdateAsync((string Root, string Subtitle, string Template) current, CancellationToken token)
    {
        string message;
        var conflict = false;
        try
        {
            var result = await InspectAsync(false, token).ConfigureAwait(false);
            message = Summary(result);
            conflict = result.Selection == "ambiguous";
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
            return;
        }
        catch (Exception error)
        {
            message = error.Message;
        }
        app.Invoke(() =>
        {
            if (!token.IsCancellationRequested && inspected == current && Fields == current)
            {
                Banner.Text = message;
                ambiguous = conflict;
            }
        });
    }
}
