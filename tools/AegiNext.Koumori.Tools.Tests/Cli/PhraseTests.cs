using System.Text.Json;
using AegiNext.Koumori.Tools.Cli;
using AegiNext.Koumori.Tools.Core;
using Terminal.Gui.Text;

namespace AegiNext.Koumori.Tools.Tests.Cli;

public sealed class PhraseTests : IDisposable
{
    private readonly DirectoryInfo root = Directory.CreateTempSubdirectory("koumori phrases ");

    public PhraseTests()
    {
        File.WriteAllText(Path.Combine(root.CreateSubdirectory("scripts").FullName, "koumori.ps1"), "");
        File.WriteAllText(Path.Combine(root.CreateSubdirectory("configs").FullName, "corpus.json"), "{}");
        var python = OperatingSystem.IsWindows() ? Path.Combine("Scripts", "python.exe") : Path.Combine("bin", "python");
        var path = Path.Combine(root.FullName, ".venv", python);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, "");
    }

    [Theory]
    [InlineData("phrase-analyze", WorkflowStage.PhraseAnalyze, "analyze", "--summary-only")]
    [InlineData("phrase-train", WorkflowStage.PhraseTrain, "train", "--device")]
    public void WorkflowStagesUseTheProjectPython(string verb, WorkflowStage stage, string action, string flag)
    {
        var request = CliArguments.Parse([verb, "--version", "v2"]).Request!;
        Assert.Equal(stage, request.Stage);
        var command = WorkflowCommand.Build(root.FullName, request);
        Assert.Contains(".venv", command.FileName);
        string[] expected = ["-B", "-m", "koumori.ml.phrase_workflow", "--root", root.FullName, "--version", "v2", action, flag];
        Assert.Equal(stage == WorkflowStage.PhraseTrain ? [.. expected, "auto"] : expected, command.ArgumentList);
        Assert.Throws<ArgumentException>(() => CliArguments.Parse([verb, "--version", "v2", "--epochs", "6"]));
    }

    [Fact]
    public void FeedbackSourcesArePairedAndValidOnlyForPhraseTraining()
    {
        var context = root.CreateSubdirectory("old context").FullName;
        var manifest = Path.Combine(root.FullName, "review.json");
        File.WriteAllText(manifest, "{}");
        string[] pair = ["--previous-context", "old context", "--feedback-manifest", "review.json"];
        string[] train = ["phrase-train", "--version", "v2"];
        Assert.Throws<ArgumentException>(() => CliArguments.Parse([.. train, .. pair[..2]]));
        Assert.Throws<ArgumentException>(() => CliArguments.Parse([.. train, .. pair[2..]]));
        Assert.Throws<ArgumentException>(() => CliArguments.Parse(["phrase-analyze", "--version", "v2", .. pair]));
        var request = CliArguments.Parse([.. train, .. pair, "--device", "mps"]).Request!;
        var command = WorkflowCommand.Build(root.FullName, WorkflowCommand.Validate(root.FullName, request));
        Assert.Equal(["--device", "mps", "--previous-context", context, "--feedback-manifest", manifest],
            command.ArgumentList.TakeLast(6));
    }

    [Fact]
    public void BoundaryStagesRouteToTheAuditedPhraseWorker()
    {
        string[] version = ["--version", "v2"];
        foreach (var verb in new[] { "boundary-audit", "boundary-train", "boundary-evaluate" })
        {
            var args = CliArguments.Parse([verb, .. version]);
            var command = WorkflowCommand.Build(root.FullName, WorkflowCommand.Validate(root.FullName, args.Request!));
            Assert.Contains("koumori.ml.phrase_workflow", command.ArgumentList);
            Assert.Equal(verb, command.ArgumentList[7]);
            Assert.Equal(verb == "boundary-train" ? ["--device", "auto"] : Array.Empty<string>(), command.ArgumentList.Skip(8));
            Assert.Throws<ArgumentException>(() => CliArguments.Parse([verb, .. version, "--epochs", "23"]));
        }
        var training = CliArguments.Parse(["boundary-train", .. version, "--device", "cpu"]).Request!;
        Assert.Equal("cpu", WorkflowCommand.Build(root.FullName, training).ArgumentList.Last());
        var evaluate = CliArguments.Parse(["boundary-evaluate", .. version, "--trial", "t_02"]).Request!;
        Assert.Equal(["--trial", "t_02"], WorkflowCommand.Build(root.FullName, evaluate).ArgumentList.TakeLast(2));
        Assert.Throws<ArgumentException>(() => CliArguments.Parse(["boundary-train", .. version, "--trial", "test"]));
        Assert.Throws<ArgumentException>(() => WorkflowCommand.Validate(root.FullName, evaluate with { Trial = "../outside" }));
    }

    [Theory]
    [InlineData("rank-train", "候选排序训练")]
    [InlineData("rank-evaluate", "候选排序评测")]
    public void RankingStagesAgreeWithTheTerminalAndUseOnlyTheirOwnOptions(string verb, string label)
    {
        var trial = Guid.NewGuid().ToString("N");
        string[] args = [verb, "--version", "prepared"];
        var training = verb == "rank-train";
        var request = CliArguments.Parse(args).Request!;
        Assert.Equal(label, WorkflowDialog.Name(request.Stage));
        Assert.NotEmpty(WorkflowDialog.Description(request.Stage));
        Assert.Equal(training, WorkflowOptions.Supports(request.Stage, "--device"));
        Assert.Equal(!training, WorkflowOptions.Supports(request.Stage, "--trial"));
        string[] prefix = ["-B", "-m", "koumori.ml.phrase_workflow", "--root", root.FullName, "--version", "prepared", verb];
        var defaults = WorkflowCommand.Build(root.FullName, WorkflowCommand.Validate(root.FullName, request));
        Assert.Equal(training ? [.. prefix, "--device", "auto"] : prefix, defaults.ArgumentList);
        string[] option = training ? ["--device", "mps"] : ["--trial", trial];
        var custom = CliArguments.Parse([.. args, .. option]).Request!;
        var command = WorkflowCommand.Build(root.FullName, WorkflowCommand.Validate(root.FullName, custom));
        Assert.Equal([.. prefix, .. option], command.ArgumentList);
        Assert.Throws<ArgumentException>(() => CliArguments.Parse([verb]));
        Assert.Throws<ArgumentException>(() => CliArguments.Parse([.. args, "--epochs", "6"]));
        Assert.Throws<ArgumentException>(() => CliArguments.Parse([.. args, training ? "--trial" : "--device", "cpu"]));
        Assert.Throws<ArgumentException>(() => WorkflowCommand.Validate(root.FullName, request with { Trial = "../outside" }));
        Assert.Throws<ArgumentException>(() => WorkflowCommand.Validate(root.FullName, request with { Trial = "abc" }));
        Assert.Throws<ArgumentException>(() => WorkflowCommand.Validate(root.FullName, request with { Trial = new string('A', 32) }));
    }

    [Theory]
    [InlineData("vocal-train", "声学起止训练", "排序实验编号", "auto")]
    [InlineData("vocal-evaluate", "声学起止评测", "声学实验编号", null)]
    [InlineData("pair-train", "成对换气训练", "声学实验编号", "cpu")]
    [InlineData("pair-evaluate", "成对换气评测", "换气实验编号", null)]
    [InlineData("repair-train", "断句修复训练", "换气实验编号", "cpu")]
    [InlineData("repair-evaluate", "断句修复评测", "修复实验编号", null)]
    [InlineData("release-train", "收声训练", "断句修复实验编号", "cpu")]
    [InlineData("release-evaluate", "收声评测", "收声实验编号", null)]
    [InlineData("dual-train", "双时间训练", "收声实验编号", "cpu")]
    [InlineData("dual-evaluate", "双时间评测", "双时间实验编号", null)]
    [InlineData("internal-train", "句内断句训练", "双时间实验编号", "cpu")]
    [InlineData("internal-evaluate", "句内断句评测", "句内断句实验编号", null)]
    public void LinkedExperimentsForwardTheCorrectTrialAndDevice(string verb, string label, string trialLabel, string? defaultDevice)
    {
        string[] args = [verb, "--version", "prepared"];
        var training = defaultDevice is not null;
        var request = CliArguments.Parse(args).Request!;
        Assert.Equal(label, WorkflowDialog.Name(request.Stage));
        Assert.Contains(trialLabel, WorkflowDialog.Description(request.Stage));
        Assert.Equal(trialLabel, request.Stage.TrialLabel());
        Assert.True(trialLabel.GetColumns() < WorkflowDialog.FieldLabelWidth);
        Assert.True(WorkflowOptions.Supports(request.Stage, "--trial"));
        Assert.Equal(training, WorkflowOptions.Supports(request.Stage, "--device"));
        string[] prefix = ["-B", "-m", "koumori.ml.phrase_workflow", "--root", root.FullName, "--version", "prepared", verb];
        var defaults = WorkflowCommand.Build(root.FullName, WorkflowCommand.Validate(root.FullName, request));
        Assert.Equal(training ? [.. prefix, "--device", defaultDevice!] : prefix, defaults.ArgumentList);
        var trial = Guid.NewGuid().ToString("N");
        string[] custom = training ? ["--device", "mps", "--trial", trial] : ["--trial", trial];
        var selected = CliArguments.Parse([.. args, .. custom]).Request!;
        var command = WorkflowCommand.Build(root.FullName, WorkflowCommand.Validate(root.FullName, selected));
        Assert.Equal([.. prefix, .. custom], command.ArgumentList);
        Assert.Throws<ArgumentException>(() => CliArguments.Parse([verb]));
        Assert.Throws<ArgumentException>(() => CliArguments.Parse([.. args, "--epochs", "6"]));
        Assert.Throws<ArgumentException>(() => CliArguments.Parse([.. args, "--seeds", "17"]));
        Assert.Throws<ArgumentException>(() => CliArguments.Parse([.. args, "--blind"]));
        foreach (var invalid in new[] { "../outside", "abc", new string('A', 32), new string('z', 32) })
        {
            Assert.Throws<ArgumentException>(() => WorkflowCommand.Validate(root.FullName, request with { Trial = invalid }));
        }
        if (training)
        {
            Assert.Equal(defaultDevice, new WorkflowRequest(request.Stage, "prepared").Device);
            foreach (var device in new[] { "cpu", "auto", "mps", "cuda" })
            {
                var explicitDevice = CliArguments.Parse([.. args, "--device", device]).Request!;
                Assert.Equal(device, WorkflowCommand.Build(root.FullName, WorkflowCommand.Validate(root.FullName, explicitDevice)).ArgumentList.Last());
            }
        }
        else
        {
            Assert.Throws<ArgumentException>(() => CliArguments.Parse([.. args, "--device", "cpu"]));
        }
    }

    [Theory]
    [InlineData("start")]
    [InlineData("end")]
    public void SingleEdgeAndBlindModeSurviveTheCliRoundTrip(string decision)
    {
        var args = CliArguments.Parse(["phrase-review", "--blind", "--version", "v", "--case-id", "id",
            "--revision", "rev", "--decision", decision, "--start", "0.12", "--end", "1.89", "--time", "0.5",
            "--slot", "2"]);
        Assert.True(args.Blind);
        Assert.Equal(decision, args.Review!.Decision);
        var command = PhraseService.Build(root.FullName, args.Identifier, args.Review, args.Blind);
        Assert.Contains("--blind", command.ArgumentList);
        Assert.Contains(decision, command.ArgumentList);
        Assert.True(CliArguments.Parse(["phrase-list", "--version", "v", "--blind"]).Blind);
        Assert.Throws<ArgumentException>(() => CliArguments.Parse(["phrase-list", "--blind", "--blind", "--version", "v"]));
        Assert.Throws<ArgumentException>(() => CliArguments.Parse(["boundary-train", "--blind", "--version", "v"]));
    }

    [Fact]
    public void BlindQueuesDoNotExposeAssistedDataAndSuggestionsAreOptional()
    {
        var path = JsonSerializer.Serialize(Path.Combine(root.FullName, "audio.wav"));
        var json = $$"""
            {"version":"v","cases":[{"id":"id","recording_id":"rec","audio_path":{{path}},"project":"A",
            "kind":"range_uncertain","start":1,"end":2,"time":1.5,"slot":0,"slots":3,"duration":10,"predicted":[],
            "revision":"rev","decision":null,"source_group_id":"shared","annotation_count":4,"usable_edges":5,
            "suggested_start":0.95,"suggested_end":1.98,"evidence":["weak_tail"],"representative":true,"split":"train"}]}
            """;
        var item = Assert.Single(PhraseService.ReadQueue("v", json).Cases);
        Assert.Equal(new PhraseInterval(.95m, 1.98m), item.Suggestion());
        Assert.True(PhraseLabels.Filter("代表 范围不确定 weak_tail", true)(item));
        Assert.Equal(5, item.UsableEdges);
        Assert.Equal(4, item.AnnotationCount);
        Assert.Throws<InvalidDataException>(() => PhraseService.ReadQueue("v", json, true));
        Assert.Throws<InvalidDataException>(() => PhraseService.ReadQueue("v", json.Replace("\"kind\":", "\"blind\":true,\"kind\":"), true));
        Assert.Null((item with { Blind = true }).Suggestion());
    }

    [Fact]
    public void ReviewPreservesOpaqueIdsAndFractionalSeconds()
    {
        var args = CliArguments.Parse(["phrase-review", "--version", "prepared", "--case-id", "case #1", "--revision", "rev",
            "--start", "0.12", "--end", "1.89", "--time", "0.604", "--slot", "2", "--decision", "join"]);
        Assert.Equal("prepared", args.Identifier);
        Assert.Equal(new PhraseReview("case #1", "rev", "join", .12m, 1.89m, .604m, 2), args.Review);
        var command = PhraseService.Build(root.FullName, args.Identifier, args.Review);
        Assert.Contains("case #1", command.ArgumentList);
        Assert.Contains("0.604", command.ArgumentList);
    }

    [Fact]
    public void RejectsUnsupportedAndIncompleteActions()
    {
        Assert.Throws<ArgumentException>(() => CliArguments.Parse(["phrase-review", "--version", "v"]));
        Assert.Throws<ArgumentException>(() => CliArguments.Parse(["phrase-list", "--version", "v", "--decision", "ignore"]));
        Assert.Throws<ArgumentException>(() => CliArguments.Parse(["phrase-analyze", "--version", "v", "--device", "cpu"]));
        var review = new PhraseReview("id", "rev", "join", .1m, 1.5m, 2.0m, 1);
        Assert.Throws<ArgumentException>(() => review.Validate());
        Assert.Throws<ArgumentException>(() => (review with { Time = 1, Decision = "keep" }).Validate());
        Assert.Throws<ArgumentException>(() => (review with { Time = 1, Revision = "" }).Validate());
        Assert.Throws<ArgumentException>(() => (review with { Time = 1, Slot = -1 }).Validate());
        (review with { Decision = "acoustic" }).Validate();
    }

    [Fact]
    public void PlaybackClipsToTheSourceAndKeepsTheExplicitEdit()
    {
        var path = Path.Combine(root.FullName, "a b.wav");
        var row = new PhraseCase("id", "rec", "abc", path, "early_start", 1, 2, 1, 0, 3.125m, 1, [], "rev", null);
        Assert.Equal(new PhraseInterval(0, 3.125m), row.Playback(.1m, 2.8m, true));
        Assert.Equal(new PhraseInterval(.1m, 2.8m), row.Playback(.1m, 2.8m, false));
        Assert.Throws<ArgumentException>(() => row.Playback(3, 5, true));
        Assert.Throws<ArgumentException>(() => row.Review("acoustic", 1, 2, 0, 1));
        Assert.Throws<ArgumentException>(() => row.Review("ignore", 1, 2, 4, 0));
        Assert.Equal("rev", row.Review("acoustic", 1, 2, 0, 0).Revision);
    }

    [Fact]
    public async Task ReviewsCannotRunWhileTrainingWrites()
    {
        var token = TestContext.Current.CancellationToken;
        using var locked = new WorkflowManager(root.FullName).AcquireWorkspaceLock();
        var service = new PhraseService(root.FullName);
        await Assert.ThrowsAsync<InvalidOperationException>(() => service.ReviewAsync("v1",
            new("id", "rev", "split", 0, 3, 1, 0), token));
    }

    [Fact]
    public void QueueRequiresTheSameVersionAndCompleteRevisionData()
    {
        var json = $$"""
            {"version":"v1","cases":[{"id":"id","recording_id":"rec","audio_path":{{JsonSerializer.Serialize(Path.Combine(root.FullName, "audio.wav"))}},
             "project":"A","kind":"split","start":0.1,"end":1.1,"time":0.5,"slot":1,"slots":3,"duration":2,
             "predicted":[{"start":0.1,"end":0.5},{"start":0.5,"end":1}],"revision":"rev","decision":null}]}
            """;
        var row = Assert.Single(PhraseService.ReadQueue("v1", json).Cases);
        Assert.Equal("rec", row.RecordingId);
        Assert.Null(row.Domain);
        Assert.Null(row.Action);
        Assert.Equal("疑似误切", PhraseLabels.Description(row));
        var detailed = Assert.Single(PhraseService.ReadQueue("v1",
            json.Replace("\"kind\":", "\"domain\":\"singing\",\"action\":\"boundary\",\"kind\":")).Cases);
        Assert.Equal("演唱 · 断点 · 疑似误切", PhraseLabels.Description(detailed));
        Assert.True(PhraseLabels.Filter("演唱 断点", true)(detailed));
        Assert.True(PhraseLabels.Filter("Singing boundary", true)(detailed));
        Assert.False(PhraseLabels.Filter("对白", true)(detailed));
        Assert.True(PhraseLabels.Filter("对白 区间", false)(detailed with { Domain = "speech", Action = "interval" }));
        Assert.False(PhraseLabels.Filter("断点", true)(row));
        Assert.Equal(2, row.Predicted.Count);
        Assert.Equal(.1m, row.Start);
        Assert.Throws<InvalidDataException>(() => PhraseService.ReadQueue("v2", json));
        Assert.Throws<InvalidDataException>(() => PhraseService.ReadQueue("v1", json.Replace("\"rev\"", "\"\"")));
    }

    public void Dispose()
    {
        root.Delete(true);
    }
}
