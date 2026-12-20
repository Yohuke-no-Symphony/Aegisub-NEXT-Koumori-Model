namespace AegiNext.Koumori.Tools.Core;

/// <summary>An explicit human decision with source seconds and an optimistic revision check.</summary>
public sealed record PhraseReview(string CaseId, string Revision, string Decision,
    decimal Start, decimal End, decimal Time, int Slot)
{
    /// <summary>Checks the decision before starting the annotation writer.</summary>
    public void Validate()
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(CaseId);
        ArgumentException.ThrowIfNullOrWhiteSpace(Revision);
        if (Decision is not ("acoustic" or "start" or "end" or "join" or "split" or "overlap" or "ignore"))
        {
            throw new ArgumentException("复核操作必须是 acoustic、start、end、join、split、overlap 或 ignore。");
        }
        if (Start < 0 || End <= Start || Time < 0 || Slot < 0)
        {
            throw new ArgumentException("时间和声部编号不能为负，结束时间必须晚于开始时间。");
        }
        if (Decision is "join" or "split" or "overlap" && (Time < Start || Time > End))
        {
            throw new ArgumentException("断点需要位于复核区间内。");
        }
    }
}
