using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Desktop.ViewModels;

internal sealed record SampleItem(SampleEntry Source)
{
    public string Duration => TimeSpan.FromSeconds(Source.DurationSeconds).ToString(Source.DurationSeconds >= 3600
        ? @"h\:mm\:ss" : @"mm\:ss");

    public string Format => Path.GetExtension(Source.MediaPath).TrimStart('.').ToUpperInvariant();
    public bool CanExport => Source.QuarantineReason is null;
    public string Coverage => Source.Coverage switch
    {
        "quarantined" => "已隔离",
        "complete" => "全片已校",
        "partial" => "部分已校",
        _ => "未声明"
    };
}
