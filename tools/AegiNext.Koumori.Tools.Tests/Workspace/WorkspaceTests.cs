using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Tests.Workspace;

public sealed class WorkspaceTests : IDisposable
{
    private readonly string root = Directory.CreateTempSubdirectory("koumori-tools-").FullName;

    [Fact]
    public async Task RespectsConfigAndReportsOnlyPublishedVersions()
    {
        var token = TestContext.Current.CancellationToken;
        Write("configs/corpus.json", """{"source_root":"../archive","source_manifest":"../custom.json"}""");
        var workspace = new TrainingWorkspace(root);
        Assert.Empty((await workspace.ReadAsync(token)).Samples);
        Write("custom.json", """
            {"items":[{"display_title":"音乐会","video_path":"v.m4a","ass_path":"v.ass",
            "duration_seconds":120,"completeness":"partial","recovered_event_count":14,
            "supervised_recovered_event_count":12,"pending_events":2}]}
            """);
        Write("artifacts/analyses/.working/analysis.json", "{}");
        Write("artifacts/analyses/v1/analysis.json", """
            {"valid":true,"pair_count":1,"partial_pairs":1,"known_seconds":111.25,
             "domain_event_counts":{"speech":4,"singing":8},
             "recordings":[{"title":"音乐会","completeness":"partial","within_checked_coverage":12,
             "outside_checked_coverage":2,"structural_exclusions":3,"pending_events":2}]}
            """);
        Write("artifacts/prepared/v1/corpus.json", "{}");
        Write("artifacts/runs/v1/selected.json", """{"seed":29,"macro_f1_50ms":0.76}""");
        var snapshot = await workspace.ReadAsync(token);
        var item = Assert.Single(snapshot.Samples);
        Assert.Equal(Path.Combine(root, "archive", "v.m4a"), item.MediaPath);
        Assert.Equal(12, item.Events);
        Assert.Equal("v1", Assert.Single(snapshot.Analyses));
        Assert.Equal("v1", Assert.Single(snapshot.Prepared));
        var run = await workspace.ReadRunAsync(Assert.Single(snapshot.Runs), token);
        Assert.Equal(29, run.Seed);
        var analysis = await workspace.ReadAnalysisAsync("v1", token);
        Assert.True(analysis.Valid);
        Assert.Equal(111.25, analysis.KnownSeconds);
        Assert.Equal(2, analysis.PendingEvents);
        Assert.Equal(8, analysis.SingingEvents);
        Assert.Equal(12, Assert.Single(analysis.Recordings).Events);
    }

    [Fact]
    public async Task SeparatesInstalledBaselineFromFeatureVersionsAndRejectsQuarantinedCaches()
    {
        var token = TestContext.Current.CancellationToken;
        var workspace = new TrainingWorkspace(root);
        var digest = new string('a', 64);
        Write("configs/corpus.json", "{}");
        Write("data/source-manifest.json", $$"""
            {"items":[{"ass_path":"a.ass","video_path":"a.mp4","completeness":"complete","video_sha256":"{{digest}}"}]}
            """);
        Write("data/quarantine.json", $$"""{"schema_version":1,"items":[{"video_sha256":"{{digest}}","reason":"错版"}]}""");
        Write("artifacts/model/manifest.json", """{"modelVersion":"stable"}""");
        Write("artifacts/runs/stable/package/manifest.json", """{"training":{"qualityAcceptance":{"status":"passed"}}}""");
        Write("artifacts/discarded/runs/old/selected.json", "{}");
        Write("artifacts/prepared/old/corpus.json", "{}");
        var snapshot = await workspace.ReadAsync(token);
        Assert.Equal("stable", snapshot.ModelVersion);
        Assert.Equal("stable", Assert.Single(snapshot.Runs));
        Assert.Equal("passed", (await workspace.ReadRunAsync("stable", token)).Quality);
        Assert.Empty(snapshot.Prepared);
        Assert.Equal("old", Assert.Single(snapshot.StalePrepared));
        Assert.Equal("错版", Assert.Single(snapshot.Samples).QuarantineReason);
        Assert.NotNull(snapshot.QuarantineHash);
        Write("artifacts/prepared/fresh/corpus.json",
            $$"""{"input_identity":{"quarantine_sha256":"{{snapshot.QuarantineHash}}"},"recordings":[]}""");
        Write("artifacts/prepared/unsafe/corpus.json", $$"""
            {"input_identity":{"quarantine_sha256":"{{snapshot.QuarantineHash}}"},"recordings":[{"media_sha256":"{{digest}}"}]}
            """);
        snapshot = await workspace.ReadAsync(token);
        Assert.Equal("fresh", Assert.Single(snapshot.Prepared));
        Assert.Empty(snapshot.ContextBases);
        Write("artifacts/context/fresh/corpus.json", "{}");
        Write("artifacts/runs/fresh/package/manifest.json", """{"schemaVersion":1}""");
        Assert.Equal("fresh", Assert.Single((await workspace.ReadAsync(token)).ContextBases));
    }

    [Fact]
    public async Task RejectsPathsAndIncompleteAnalysis()
    {
        var workspace = new TrainingWorkspace(root);
        var token = TestContext.Current.CancellationToken;
        Write("artifacts/analyses/bad/analysis.json", """{"pair_count":1,"recordings":[]}""");
        await Assert.ThrowsAsync<ArgumentException>(() => workspace.ReadAnalysisAsync("../other", token));
        await Assert.ThrowsAsync<InvalidDataException>(() => workspace.ReadAnalysisAsync("bad", token));
        await Assert.ThrowsAsync<ArgumentException>(() => workspace.ReadRunAsync("x/y", token));
    }

    private void Write(string name, string content)
    {
        var path = Path.Combine(root, name);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, content);
    }

    public void Dispose()
    {
        Directory.Delete(root, true);
    }
}
