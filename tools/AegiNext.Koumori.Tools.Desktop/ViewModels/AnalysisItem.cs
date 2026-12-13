using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed record AnalysisItem(AnalysisRow Source)
{
    public string Coverage => Source.Coverage switch
    {
        "complete" => "全片已校",
        "partial" => "部分已校",
        _ => "未声明"
    };
    public string Overlaps => Source.HasOverlapCounts ? Source.OverlapEvents.ToString() : "—";

    public IReadOnlyList<string> Issues => Source.Pending.Select(item =>
    {
        var reason = item.Reason switch
        {
            "mapping_unmapped" => "未映射",
            "mapping_conflict" => "规则冲突",
            "mapping_pending" => "待复核",
            "mapping_unresolved_translation" => "译文未配对",
            _ => item.Reason
        };
        return $"第 {item.Line} 行  ·  {item.Start:0.00}–{item.End:0.00} 秒  ·  {reason}  ·  {item.Style}   {item.Text}";
    }).ToArray();
}
