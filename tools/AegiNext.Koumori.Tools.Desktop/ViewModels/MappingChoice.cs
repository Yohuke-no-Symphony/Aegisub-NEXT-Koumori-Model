using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed record MappingChoice(string Label, string Path, string Detail)
{
    public static MappingChoice ForTemplate(MappingOption option)
    {
        var scope = option.Source switch
        {
            "local" => "本机",
            "project" => "工程",
            "snapshot" => "登记快照",
            _ => "外部"
        };
        var hits = option.Total > 0 ? $"  ·  {option.Matched}/{option.Total} 行" : "";
        return new($"{scope}  ·  {option.Name}{hits}", option.Path, option.Path);
    }

    public static MappingChoice Automatic(MappingInspection? result = null)
    {
        var match = result?.Profiles.FirstOrDefault(item => item.Path == result.SelectedPath);
        var label = result?.Selection switch
        {
            "snapshot" => $"沿用登记快照  ·  {match?.Name}",
            "auto" => $"自动  ·  {match?.Name}  ·  {match?.Matched}/{match?.Total} 行",
            "ambiguous" => "多个或部分模板匹配，请手动选择",
            "none" when result.Rows.Count > 0 => "自动  ·  未匹配到模板",
            _ => "自动选择"
        };
        return new(label, "", result?.SelectedPath ?? label);
    }
}
