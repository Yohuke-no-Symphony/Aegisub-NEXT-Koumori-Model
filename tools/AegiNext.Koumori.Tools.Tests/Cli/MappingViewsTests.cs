using AegiNext.Koumori.Tools.Cli;
using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Tests.Cli;

public sealed class MappingViewsTests
{
    [Theory]
    [InlineData("manual", "手动")]
    [InlineData("auto", "自动")]
    [InlineData("snapshot", "快照")]
    public void SummaryUsesResolvedPathEvenIfAnotherTemplateMatchesMoreRows(string selection, string expected)
    {
        MappingOption[] profiles =
        [
            new("其它", "first.json", "local", 9, 9),
            new("演唱", "selected.json", "project", 7, 9)
        ];
        var summary = MappingViews.Summary(new([], profiles, "selected.json", selection, []));
        Assert.Contains(expected, summary);
        Assert.Contains("演唱", summary);
        Assert.Contains("7/9", summary);
        Assert.DoesNotContain("其它", summary);
    }

    [Fact]
    public void AmbiguousCatalogRequiresExplicitSelectionWithoutChoosingFirst()
    {
        var summary = MappingViews.Summary(new([], [new("第一项", "first.json", "local", 7, 9)],
            null, "ambiguous", []));
        Assert.Contains("手动", summary);
        Assert.DoesNotContain("第一项", summary);
    }

    [Fact]
    public void CatalogDistinguishesEquallyNamedProfilesByLocationAndHitCounts()
    {
        var local = MappingViews.Option(new("演唱", "a.json", "local", 5, 6));
        var project = MappingViews.Option(new("演唱", "b.json", "project", 6, 6));
        Assert.Contains("本机", local);
        Assert.Contains("项目", project);
        Assert.Contains("5/6", local);
        Assert.Contains("b.json", project);
    }
}
