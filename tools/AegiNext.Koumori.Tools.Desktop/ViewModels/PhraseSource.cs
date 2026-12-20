using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed record PhraseSource(string? Group, string Title, string Summary)
{
    public static string Key(PhraseCase row) => row.SourceGroupId ?? row.RecordingId;

    public static IReadOnlyList<PhraseSource> Collect(IEnumerable<PhraseCase> rows)
    {
        var groups = rows.GroupBy(Key).Select(group =>
        {
            var sample = group.First();
            var target = sample.Split == "validation" ? "验证" : "可训练";
            return new PhraseSource(group.Key, sample.Project,
                $"已确认 {sample.AnnotationCount} · {target} {sample.UsableEdges} 端点");
        }).OrderBy(item => item.Title, StringComparer.CurrentCulture).ToArray();
        return [new(null, "全部来源", $"{groups.Length} 个同源组"), .. groups];
    }
}
