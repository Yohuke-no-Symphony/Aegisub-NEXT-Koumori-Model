using System.Globalization;
using System.Text.Json;

namespace AegiNext.Koumori.Tools.Core;

internal sealed class WorkflowProgress(WorkflowRequest request)
{
    private readonly List<string> steps = [];
    private readonly uint[] seeds = [.. request.Seeds.Split(',').Select(s => uint.Parse(s, CultureInfo.InvariantCulture))];
    private string? previousLine;
    private int currentStep = -1;

    internal bool ParentRetained { get; private set; }

    internal (string Message, double? Progress)? Parse(string line)
    {
        line = line.Trim();
        if (line.Length == 0)
        {
            return null;
        }
        // The PowerShell plan prints each description before its uv invocation and repeats it at execution.
        if (currentStep < 0 && previousLine is not null && line.StartsWith("uv ", StringComparison.Ordinal))
        {
            steps.Add(previousLine);
        }
        previousLine = line;
        if (currentStep + 1 < steps.Count && steps[currentStep + 1] == line)
        {
            currentStep++;
            return (line, Fraction(0));
        }
        if (line.StartsWith("\"status\"", StringComparison.Ordinal))
        {
            line = "{" + line.TrimEnd(',') + "}";
        }
        if (!line.StartsWith('{') || !line.EndsWith('}'))
        {
            return null;
        }
        try
        {
            using var json = JsonDocument.Parse(line);
            return ParseEvent(json.RootElement);
        }
        catch (JsonException)
        {
            return null;
        }
    }

    private (string Message, double? Progress)? ParseEvent(JsonElement row)
    {
        if (row.TryGetProperty("event", out var name) && name.ValueKind == JsonValueKind.String &&
            name.GetString() == "analysis" && Read(row, "completed") is { } completed &&
            Read(row, "total") is > 0 and var count && row.TryGetProperty("phase", out var phase))
        {
            var ratio = Math.Clamp((double)completed / count, 0, 1);
            return phase.ToString() switch
            {
                "hash" => ($"核对素材指纹 {completed}/{count}", Fraction(ratio / 3)),
                "probe" => ($"正在检查 {count} 份媒体的音轨和时长", Fraction(1d / 3)),
                "labels" when row.TryGetProperty("title", out var title) =>
                    ($"分析字幕 {completed}/{count} · 累计 {Read(row, "pending")} 行待复核 · {title}", Fraction((2 + ratio) / 3)),
                _ => null
            };
        }
        if (row.TryGetProperty("status", out var status) && status.ValueKind == JsonValueKind.String &&
            status.GetString() == "parent_retained")
        {
            ParentRetained = true;
        }
        var context = request.Stage == WorkflowStage.TrainContext ||
                      request.Stage == WorkflowStage.Build && currentStep >= 0 && currentStep == steps.Count - 1;
        if (Read(row, "epoch") is { } epoch)
        {
            if (request.Stage == WorkflowStage.Refine)
            {
                return ($"增量训练第 {epoch}/{request.ContextEpochs} 轮", null);
            }
            if (context)
            {
                return ($"上下文训练第 {epoch}/{request.ContextEpochs} 轮", Fraction((double)epoch / request.ContextEpochs));
            }
            if (Read(row, "seed") is { } seed && Array.IndexOf(seeds, seed) is >= 0 and var position)
            {
                var ratio = (position + (double)epoch / request.Epochs) / seeds.Length;
                return ($"种子 {seed}，第 {epoch}/{request.Epochs} 轮", Fraction(ratio));
            }
        }
        if (Read(row, "step") is { } step && row.TryGetProperty("loss", out var loss) && loss.ValueKind == JsonValueKind.Number)
        {
            return ($"容量检查第 {step}/100 步", context || request.Stage == WorkflowStage.Refine ? null : Fraction(step / 100d));
        }
        if (Read(row, "index") is { } index && Read(row, "total") is > 0 and var total)
        {
            return ($"声学特征 {index}/{total}", Fraction((double)index / total));
        }
        if (Read(row, "batch") is { } batch && Read(row, "total_batches") is > 0 and var totalBatches)
        {
            return ($"当前批次 {batch}/{totalBatches}", null);
        }
        if (Read(row, "completed_cores") is { } done && Read(row, "total_cores") is > 0 and var cores)
        {
            return ($"当前录音上下文 {done}/{cores}", null);
        }
        return null;
    }

    private static uint? Read(JsonElement row, string property)
    {
        return row.TryGetProperty(property, out var value) && value.ValueKind == JsonValueKind.Number &&
               value.TryGetUInt32(out var number) ? number : null;
    }

    private double Fraction(double stepProgress)
    {
        var ratio = currentStep < 0 ? stepProgress : (currentStep + stepProgress) / steps.Count;
        return Math.Clamp(ratio, 0, 1);
    }
}
