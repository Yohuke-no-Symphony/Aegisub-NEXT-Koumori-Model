namespace AegiNext.Koumori.Tools.Core;

/// <summary>Shared names and filter criteria for the desktop and terminal review queues.</summary>
public static class PhraseLabels
{
    private const StringComparison COMPARISON = StringComparison.OrdinalIgnoreCase;

    /// <summary>Returns the acoustic issue reported by the detector.</summary>
    public static string Kind(string kind) => kind switch
    {
        "early_start" => "起点过早",
        "late_start" => "起点过晚",
        "early_end" => "终点过早",
        "late_end" => "终点过晚",
        "split" => "疑似误切",
        "merge" => "疑似误并",
        "miss" => "漏检",
        "extra" => "多检",
        "weak" => "弱人声",
        "blind" => "独立盲标",
        "control" => "对照",
        "reviewed" => "历史复核",
        "range_uncertain" => "范围不确定",
        "overlap" => "人声重叠",
        _ => kind
    };

    /// <summary>Returns the manual review state, independent of the model prediction.</summary>
    public static string Decision(string? decision) => decision switch
    {
        null => "待复核",
        "acoustic" => "确认区间",
        "start" => "仅起点",
        "end" => "仅终点",
        "split" => "切分",
        "join" => "续接",
        "overlap" => "重叠",
        "ignore" => "忽略",
        _ => decision
    };

    /// <summary>Explains the source of a suggested edge or of a sample selection.</summary>
    public static string Evidence(string value) => value switch
    {
        "acoustic_start" => "声学起点",
        "acoustic_end" => "声学终点",
        "model_start" => "模型起点",
        "model_end" => "模型终点",
        "insufficient_support" => "证据不足",
        "editorial_agreement" => "与编排一致",
        "weak_tail" => "弱尾",
        "late_end" => "终点过晚",
        "phrase_gap" => "换气",
        "fragmentation" => "碎句",
        "onset" => "起声",
        "singing_control" => "演唱对照",
        "overlap" => "重叠",
        "short_reply" => "短回答",
        "speech" => "对白",
        _ => value
    };

    /// <summary>Summarizes the active source group without counting the same shared recording twice.</summary>
    public static string Progress(PhraseCase item)
    {
        var target = item.Split == "validation" ? "验证端点" : "可训练端点";
        return $"同源组已确认 {item.AnnotationCount} · {target} {item.UsableEdges}";
    }

    /// <summary>Formats the non-blind evidence without exposing suggestions on the independent path.</summary>
    public static string Details(PhraseCase item)
    {
        if (item.Blind)
        {
            return "";
        }
        var codes = item.Evidence ?? [];
        return string.Join(" · ", (item.SelectionReason is { } reason ? codes.Prepend(reason) : codes)
            .Select(Evidence).Distinct());
    }

    /// <summary>Groups the acoustic domain, review target and detected issue without assuming absent metadata.</summary>
    public static string Description(PhraseCase item)
    {
        if (item.Blind)
        {
            return item.Split == "validation" ? "验证集 · 独立盲标" : "训练集 · 独立盲标";
        }
        var domain = Domain(item.Domain);
        var action = item.Action == item.Kind ? "" : Target(item.Action);
        return (item.Representative ? "代表 · " : "") + (domain.Length == 0 ? "" : domain + " · ")
            + (action.Length == 0 ? "" : action + " · ") + Kind(item.Kind);
    }

    /// <summary>Builds a predicate that requires all search terms to match within the same case.</summary>
    public static Func<PhraseCase, bool> Filter(string query, bool pendingOnly)
    {
        var terms = query.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        return item =>
        {
            if (pendingOnly && item.Decision is not null)
            {
                return false;
            }
            foreach (var term in terms)
            {
                if (!Matches(item, term))
                {
                    return false;
                }
            }
            return true;
        };
    }

    private static string Domain(string? domain) => domain switch
    {
        "singing" => "演唱",
        "speech" => "对白",
        "mixed" => "混合",
        "unknown" => "未分类",
        _ => domain ?? ""
    };

    private static string Target(string? action) => action switch
    {
        "boundary" => "断点",
        "interval" => "区间",
        "overlap" => "重叠",
        _ => action ?? ""
    };

    private static bool Matches(PhraseCase item, string query)
    {
        if (query is "代表" or "代表样本" or "representative")
        {
            return item.Representative;
        }
        if (query is "训练" or "训练集" or "train")
        {
            return item.Split == "train";
        }
        if (query is "验证" or "验证集" or "validation")
        {
            return item.Split == "validation";
        }
        if (query is "演唱" or "对白" or "混合" or "未分类")
        {
            return Domain(item.Domain) == query;
        }
        if (query is "断点" or "区间" or "重叠")
        {
            return Target(item.Action) == query;
        }
        return item.Project.Contains(query, COMPARISON) || item.RecordingId.Contains(query, COMPARISON)
            || item.Id.Contains(query, COMPARISON) || item.Kind.Contains(query, COMPARISON)
            || Kind(item.Kind).Contains(query, COMPARISON) || Decision(item.Decision).Contains(query, COMPARISON)
            || item.SourceGroupId?.Contains(query, COMPARISON) == true
            || item.Evidence?.Any(source => source.Contains(query, COMPARISON) || Evidence(source).Contains(query, COMPARISON)) == true
            || item.SelectionReason?.Contains(query, COMPARISON) == true
            || item.SelectionReason is { } reason && Evidence(reason).Contains(query, COMPARISON)
            || string.Equals(item.Domain, query, COMPARISON) || string.Equals(item.Action, query, COMPARISON);
    }
}
