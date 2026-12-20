using System.Globalization;
using System.Text.Json;

namespace AegiNext.Koumori.Tools.Core;

internal sealed class WorkflowProgress(WorkflowRequest request)
{
    private readonly List<string> steps = [];
    private readonly uint[] seeds = [.. request.Seeds.Split(',').Select(s => uint.Parse(s, CultureInfo.InvariantCulture))];
    private string? previousLine;
    private int currentStep = -1;

    private bool parentRetained;
    private bool recomputed;

    internal string Completion
    {
        get
        {
            var selection = parentRetained ? "，保留原父模型" : "";
            return request.Stage switch
            {
                WorkflowStage.BoundaryAudit => "边界标注与来源隔离审计完成，详情见任务日志。",
                WorkflowStage.BoundaryEvaluate when recomputed => $"边界评测已重算核对{selection}。未安装模型。",
                WorkflowStage.BoundaryEvaluate => $"边界评测完成{selection}。未安装模型。",
                WorkflowStage.BoundaryTrain or WorkflowStage.PhraseTrain => $"实验训练完成{selection}。未安装模型。",
                var stage when stage.IsExperimentEvaluation() && recomputed =>
                    $"{stage.ExperimentTitle()}已重算核对{selection}。未安装模型。",
                var stage when stage.IsExperimentTraining() || stage.IsExperimentEvaluation() =>
                    $"{stage.ExperimentTitle()}完成{selection}。未安装模型。",
                _ => parentRetained ? "训练完成，保留原父模型。" : "任务已完成。"
            };
        }
    }

    internal (string Message, double? Progress)? Parse(string line, bool standardError = false)
    {
        line = line.Trim();
        if (standardError)
        {
            return ParseExperimentStep(line);
        }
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

    private (string Message, double? Progress)? ParseExperimentStep(string line)
    {
        var prefix = request.Stage switch
        {
            WorkflowStage.RankTrain => "Training phrase ranker, seed ",
            WorkflowStage.VocalTrain => "Training vocal detector, seed ",
            WorkflowStage.PairTrain => "Training pause classifier, seed ",
            WorkflowStage.RepairTrain => "Training repair model, seed ",
            WorkflowStage.ReleaseTrain => "Training release model, seed ",
            WorkflowStage.DualTrain => "Training dual model, seed ",
            WorkflowStage.InternalTrain => "Training internal model, seed ",
            _ => null
        };
        if (prefix is null)
        {
            return null;
        }
        if (request.Stage is WorkflowStage.VocalTrain or WorkflowStage.PairTrain && line == "Reconstructing frozen ranker")
        {
            return ("正在重建并冻结排序模型 R2", null);
        }
        if (request.Stage == WorkflowStage.PairTrain && line == "Reconstructing frozen vocal detector")
        {
            return ("正在重建并冻结声学起止模型", null);
        }
        if (line == "Validation selection complete. Replaying all arms with the fixed primary seed")
        {
            return ($"验证完成，正在回放各组{request.Stage.ExperimentName()}结果", null);
        }
        if (line.Split(' ') is ["Reading", var count, "frozen", "training", "recordings"] && uint.TryParse(count, out _))
        {
            return ($"正在读取 {count} 份训练录音", null);
        }
        if (line.StartsWith(prefix, StringComparison.Ordinal)
            && uint.TryParse(line.AsSpan(prefix.Length), NumberStyles.None, CultureInfo.InvariantCulture, out var seed))
        {
            return ($"正在训练{request.Stage.ExperimentName()}模型，种子 {seed}", null);
        }
        return null;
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
            parentRetained = true;
        }
        if (row.TryGetProperty("recomputed", out var replay) && replay.ValueKind == JsonValueKind.True)
        {
            recomputed = true;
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
