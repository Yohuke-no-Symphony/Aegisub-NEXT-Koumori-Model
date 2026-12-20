using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace AegiNext.Koumori.Tools.Core;

/// <summary>Reads and revises difficult training examples using the audited Python workflow.</summary>
public sealed class PhraseService(string projectRoot)
{
    private static readonly JsonSerializerOptions Options = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        RespectNullableAnnotations = true,
        RespectRequiredConstructorParameters = true
    };
    private readonly string root = Path.GetFullPath(projectRoot);

    /// <summary>Loads the queue without starting inference or modifying labels.</summary>
    public Task<PhraseQueue> ListAsync(string version, CancellationToken cancellationToken = default, bool blind = false)
    {
        return RunAsync(version, null, blind, cancellationToken);
    }

    /// <summary>Saves one confirmed example and returns a fresh queue with up-to-date revisions.</summary>
    public Task<PhraseQueue> ReviewAsync(string version, PhraseReview review, CancellationToken cancellationToken = default,
        bool blind = false)
    {
        ArgumentNullException.ThrowIfNull(review);
        review.Validate();
        if (blind && review.Decision is "split" or "join")
        {
            throw new ArgumentException("独立盲标只能确认声学区间、起点、终点、重叠或忽略。");
        }
        return RunAsync(version, review, blind, cancellationToken);
    }

    private Task<PhraseQueue> RunAsync(string version, PhraseReview? review, bool blind, CancellationToken token)
    {
        return Task.Run(async () =>
        {
            WorkflowCommand.ValidateVersion(version);
            using var workspace = review is null ? null : new WorkflowManager(root).AcquireWorkspaceLock();
            var json = await ProjectProcess.RunAsync(Build(root, version, review, blind), token).ConfigureAwait(false);
            token.ThrowIfCancellationRequested();
            return ReadQueue(version, json, blind);
        }, token);
    }

    internal static PhraseQueue ReadQueue(string version, string json, bool blind = false)
    {
        var queue = JsonSerializer.Deserialize<PhraseQueue>(json, Options);
        if (queue?.Version != version || queue.Cases.Any(Invalid)
            || queue.Cases.Select(item => item.Id).Distinct(StringComparer.Ordinal).Count() != queue.Cases.Count)
        {
            throw new InvalidDataException("困难样本数据无效或版本不一致，请重新分析。");
        }
        return queue;

        bool Invalid(PhraseCase? item) => item is null || !item.IsValid || item.Blind != blind;
    }

    internal static ProcessStartInfo Build(string root, string version, PhraseReview? review, bool blind = false)
    {
        var info = Command(root, version, review is null ? "list" : "review");
        if (blind)
        {
            info.ArgumentList.Add("--blind");
        }
        if (review is not null)
        {
            info.ArgumentList.Add("--case-id");
            info.ArgumentList.Add(review.CaseId);
            info.ArgumentList.Add("--revision");
            info.ArgumentList.Add(review.Revision);
            info.ArgumentList.Add("--decision");
            info.ArgumentList.Add(review.Decision);
            info.ArgumentList.Add("--start");
            info.ArgumentList.Add(review.Start.ToString(CultureInfo.InvariantCulture));
            info.ArgumentList.Add("--end");
            info.ArgumentList.Add(review.End.ToString(CultureInfo.InvariantCulture));
            info.ArgumentList.Add("--time");
            info.ArgumentList.Add(review.Time.ToString(CultureInfo.InvariantCulture));
            info.ArgumentList.Add("--slot");
            info.ArgumentList.Add(review.Slot.ToString(CultureInfo.InvariantCulture));
        }
        return info;
    }

    internal static ProcessStartInfo Command(string root, string version, string action)
    {
        var info = ProjectProcess.Python(root, "koumori.ml.phrase_workflow");
        info.ArgumentList.Add("--version");
        info.ArgumentList.Add(version);
        info.ArgumentList.Add(action);
        return info;
    }
}
