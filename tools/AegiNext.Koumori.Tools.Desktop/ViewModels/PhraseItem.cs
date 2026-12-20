using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed record PhraseItem(PhraseCase Source)
{
    public string Kind => PhraseLabels.Description(Source);
    public string Status => PhraseLabels.Decision(Source.Decision);
    public string IgnoreLabel => Source.Blind && Source.Decision is null ? "完成本窗" : "忽略";
    public string Range => $"{Source.Start:0.###} – {Source.End:0.###} 秒";
    public string Original => Format(Source.Original());
    public string Suggestion => Source.Suggestion() is { } span ? Format(span) : "无建议";
    public bool HasSuggestion => Source.Suggestion() is not null;
    public string Evidence => PhraseLabels.Details(Source);
    public string Progress => PhraseLabels.Progress(Source);
    public string Predicted => Source.Predicted.Count == 0 ? "未检测到区间"
        : string.Join("  /  ", Source.Predicted.Select(item => $"{item.Start:0.###} – {item.End:0.###} 秒"));
    public string Channel => $"声部（0–{Source.Slots - 1}）";

    private static string Format(PhraseInterval span) => $"{span.Start:0.###} – {span.End:0.###} 秒";
}
