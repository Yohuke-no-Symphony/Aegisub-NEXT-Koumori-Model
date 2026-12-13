using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Tests.Workspace;

public sealed class MappingTests : IDisposable
{
    private readonly string root = Directory.CreateTempSubdirectory("mapping-test-").FullName;

    [Fact]
    public async Task TemplateRoundTripPreservesNullAndBlankSelectorsWithoutOverwritingSnapshots()
    {
        var token = TestContext.Current.CancellationToken;
        var service = new MappingService(root);
        var path = Path.Combine(root, "模板.json");
        var profile = new MappingProfile(1, "示例", [new("*", null, "", "合唱", "singing", "ja", "primary", true)]);
        await service.SaveAsync(path, profile, cancellationToken: token);
        var restored = await service.LoadAsync(path, token);
        Assert.Equal(profile.Name, restored.Name);
        Assert.Equal(profile.Rules[0], Assert.Single(restored.Rules));
        await Assert.ThrowsAsync<IOException>(() => service.SaveAsync(path, profile, cancellationToken: token));

        File.Move(path, Path.Combine(root, "mapping-profile.json"));
        File.WriteAllText(Path.Combine(root, "registration.json"), "{}");
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            service.SaveAsync("mapping-profile.json", profile, true, token));
        Assert.Empty(Directory.GetFiles(root, "*.tmp"));
    }

    [Fact]
    public async Task LocalTemplateIsManagedOnlyInItsOwnDirectoryAndRequiresExplicitSelectionToUpdate()
    {
        var service = new MappingService(root);
        var token = TestContext.Current.CancellationToken;
        var profile = new MappingProfile(1, "乐队", [new("Vocal", "", "", "主唱", "singing", "ja", "primary", false)]);
        var path = await service.SaveLocalAsync(profile, cancellationToken: token);
        Assert.Equal(Path.Combine(root, "data", "mappings", "乐队.json"), path);
        await Assert.ThrowsAsync<IOException>(() => service.SaveLocalAsync(profile, cancellationToken: token));
        await Assert.ThrowsAsync<ArgumentException>(() =>
            service.SaveLocalAsync(profile with { Name = "../overwrite" }, cancellationToken: token));
        await service.SaveLocalAsync(profile with { Rules = [] }, path, token);
        Assert.Empty((await service.LoadAsync(path, token)).Rules);
    }

    [Fact]
    public async Task RejectsMalformedTemplateAndUnknownRuleUsage()
    {
        var service = new MappingService(root);
        var token = TestContext.Current.CancellationToken;
        var invalid = new MappingProfile(1, "样本", [new("*", "", "", "", "speech", "zh", "guess", false)]);
        await Assert.ThrowsAsync<InvalidDataException>(() =>
            service.SaveAsync("bad.json", invalid, cancellationToken: token));
        Assert.False(File.Exists(Path.Combine(root, "bad.json")));
        File.WriteAllText(Path.Combine(root, "bad.json"), """{"schema_version":2,"name":"Bad","rules":[]}""");
        await Assert.ThrowsAsync<InvalidDataException>(() => service.LoadAsync("bad.json", token));
    }

    [Theory]
    [InlineData(".m4a")]
    [InlineData(".WAV")]
    [InlineData(".mp3")]
    [InlineData(".flac")]
    [InlineData(".Mp4")]
    public void DiscoversSingleCompanionAndRejectsAmbiguousMedia(string extension)
    {
        var ass = Path.Combine(root, "素材.ass");
        var audio = Path.ChangeExtension(ass, extension);
        File.WriteAllText(audio, "");
        File.WriteAllText(ass, "");
        Assert.Equal(audio, SampleFileSelection.SelectFiles([ass]).VideoPath);
        Assert.Equal(ass, SampleFileSelection.SelectFiles([audio]).AssPath);
        File.WriteAllText(Path.ChangeExtension(ass, ".mkv"), "");
        Assert.NotNull(SampleFileSelection.SelectFiles([ass]).ErrorMessage);
    }

    public void Dispose()
    {
        Directory.Delete(root, true);
    }
}
