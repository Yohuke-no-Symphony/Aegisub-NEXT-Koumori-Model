using System.Text.Json.Serialization;

namespace AegiNext.Koumori.Tools.Core;

/// <summary>One reviewable training example and the revision of its source annotations.</summary>
public sealed record PhraseCase(
    string Id,
    [property: JsonPropertyName("recording_id")] string RecordingId,
    string Project,
    [property: JsonPropertyName("audio_path")] string AudioPath,
    string Kind,
    decimal Start,
    decimal End,
    decimal Time,
    int Slot,
    decimal Duration,
    int Slots,
    IReadOnlyList<PhraseInterval> Predicted,
    string Revision,
    string? Decision,
    string? Domain = null,
    string? Action = null,
    [property: JsonPropertyName("suggested_start")] decimal? SuggestedStart = null,
    [property: JsonPropertyName("suggested_end")] decimal? SuggestedEnd = null,
    IReadOnlyList<string>? Evidence = null,
    bool Representative = false,
    [property: JsonPropertyName("representative_rank")] int? RepresentativeRank = null,
    [property: JsonPropertyName("selection_reason")] string? SelectionReason = null,
    [property: JsonPropertyName("source_group_id")] string? SourceGroupId = null,
    bool Blind = false,
    [property: JsonPropertyName("annotation_count")] int AnnotationCount = 0,
    [property: JsonPropertyName("usable_edges")] int UsableEdges = 0,
    string? Split = null,
    [property: JsonPropertyName("original_start")] decimal? OriginalStart = null,
    [property: JsonPropertyName("original_end")] decimal? OriginalEnd = null)
{
    /// <summary>Keeps the original listening bounds distinct from later manual edits.</summary>
    public PhraseInterval Original() => new(OriginalStart ?? Start, OriginalEnd ?? End);

    /// <summary>Moves just one edge by 10 ms without crossing the recording or its other edge.</summary>
    public PhraseInterval Nudge(decimal start, decimal end, string direction)
    {
        var step = direction.EndsWith('+') ? .01m : -.01m;
        return direction switch
        {
            "start+" or "start-" when start + step >= 0 && start + step < end => new(start + step, end),
            "end+" or "end-" when end + step > start && end + step <= Duration => new(start, end + step),
            _ => new(start, end)
        };
    }

    /// <summary>Returns the suggested listening range without silently accepting the suggestion.</summary>
    public PhraseInterval? Suggestion(decimal? currentStart = null, decimal? currentEnd = null)
    {
        var left = SuggestedStart ?? currentStart ?? OriginalStart ?? Start;
        var right = SuggestedEnd ?? currentEnd ?? OriginalEnd ?? End;
        return !Blind && (SuggestedStart.HasValue || SuggestedEnd.HasValue) && left >= 0 && right > left && right <= Duration
            ? new(left, right) : null;
    }

    /// <summary>Validates an explicit human decision against this recording and its available slots.</summary>
    public PhraseReview Review(string decision, decimal start, decimal end, decimal time, int slot)
    {
        var review = new PhraseReview(Id, Revision, decision, start, end, time, slot);
        review.Validate();
        if (time > Duration || end > Duration || slot >= Slots)
        {
            throw new ArgumentException($"时间不能超过 {Duration:0.###} 秒，声部编号应为 0 至 {Slots - 1}。");
        }
        return review;
    }

    /// <summary>Bounds playback context to the recording without changing the editable interval.</summary>
    public PhraseInterval Playback(decimal start, decimal end, bool withContext)
    {
        if (start < 0 || end <= start || end > Duration)
        {
            throw new ArgumentException($"试听区间需要位于 0 到 {Duration:0.###} 秒之间，结束应晚于开始。");
        }
        return withContext ? new(Math.Max(0, start - 1), Math.Min(Duration, end + 1)) : new(start, end);
    }

    internal bool IsValid => !string.IsNullOrWhiteSpace(Id) && !string.IsNullOrWhiteSpace(Revision)
        && !string.IsNullOrWhiteSpace(RecordingId) && Path.IsPathFullyQualified(AudioPath)
        && Start >= 0 && End > Start && End <= Duration && Time >= 0 && Time <= Duration
        && Slot >= 0 && Slot < Slots && Predicted.All(item => item is { Start: >= 0 } && item.End > item.Start)
        && AnnotationCount >= 0 && UsableEdges >= 0
        && (OriginalStart ?? Start) >= 0 && (OriginalEnd ?? End) > (OriginalStart ?? Start)
        && (OriginalEnd ?? End) <= Duration
        && (!Blind || (Predicted.Count == 0 && SuggestedStart is null && SuggestedEnd is null
            && Evidence is not { Count: > 0 } && !Representative && Split is "train" or "validation"))
        && (Blind || Split is null or "train");
}
