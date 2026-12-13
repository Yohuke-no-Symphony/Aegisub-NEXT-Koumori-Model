using AegiNext.Koumori.Tools.Cli;
using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Tests.Cli;

public sealed class WorkspaceViewsTests
{
    [Fact]
    public void QuarantinedSampleShowsTheReasonWithoutPresentingItAsUsable()
    {
        var entry = new SampleEntry("演唱", "sample.wav", "sample.ass", "quarantined", 0, 0,
            QuarantineReason: "映射快照校验失败");
        var text = WorkspaceViews.Sample(entry);
        Assert.StartsWith("已隔离", text);
        Assert.Contains("映射快照校验失败", text);
        Assert.Contains("演唱", text);
        Assert.DoesNotContain("音轨", text);
    }

    [Fact]
    public void NormalSampleRetainsCoverageAndStreamInformation()
    {
        var entry = new SampleEntry("演唱", "sample.wav", "sample.ass", "full", 2, 4, 1, 2);
        var text = WorkspaceViews.Sample(entry);
        Assert.StartsWith("full  4 条  待定 2  音轨 1", text);
        Assert.Contains("演唱  sample.wav  sample.ass", text);
    }
}
