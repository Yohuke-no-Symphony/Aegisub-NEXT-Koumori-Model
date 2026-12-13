using AegiNext.Koumori.Tools.Cli;
using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Tests.Cli;

public sealed class CliArgumentsTests
{
    [Fact]
    public void NoSubcommandOpensManagerAndOldPrefillNeverImports()
    {
        Assert.Equal(CliMode.Terminal, CliArguments.Parse([]).Mode);
        var prefill = CliArguments.Parse(["--video", "clip.mkv", "--ass", "clip.ass", "--fully-checked"]);
        Assert.Equal(CliMode.ImportForm, prefill.Mode);
        Assert.Equal("clip.mkv", prefill.Import!.VideoPath);
        Assert.Equal(CliMode.ImportForm, CliArguments.Parse(["clip.mp4", "clip.ass"]).Mode);
        Assert.Equal(CliMode.ImportForm, CliArguments.Parse(["import-form"]).Mode);
    }

    [Fact]
    public void ExplicitImportPreservesLiteralPathsAndStreamZero()
    {
        var input = CliArguments.Parse(["import", "--project", ".", "--video", "a song.m4a",
            "--title", "hello $(echo unexpected)", "--ass", "clip.ass", "--fully-checked", "--domain", "mixed",
            "--audio-stream-index", "0", "--mapping-profile", "a map.json", "--use-selected-media"]);
        Assert.Equal(CliMode.Import, input.Mode);
        Assert.Equal(0, input.Import!.AudioStreamIndex);
        Assert.Equal("a map.json", input.Import.MappingProfile);
        Assert.True(input.Import.UseSelectedMedia);
        Assert.Equal("hello $(echo unexpected)", input.Import.Title);
        Assert.Equal(SampleDomain.Mixed, input.Import.Domain);
    }

    [Theory]
    [InlineData("status", WorkflowStage.Status)]
    [InlineData("analyze", WorkflowStage.Analyze)]
    [InlineData("export", WorkflowStage.ExportSegments)]
    [InlineData("prepare", WorkflowStage.Prepare)]
    [InlineData("check-baseline", WorkflowStage.CheckBaseline)]
    [InlineData("refine", WorkflowStage.Refine)]
    [InlineData("train", WorkflowStage.Train)]
    [InlineData("context", WorkflowStage.Context)]
    [InlineData("train-context", WorkflowStage.TrainContext)]
    [InlineData("build", WorkflowStage.Build)]
    public void StagesHaveUnambiguousNames(string name, WorkflowStage stage)
    {
        string[] fields = stage switch
        {
            WorkflowStage.Status => [],
            WorkflowStage.TrainContext => ["--version", "v2", "--base-version", "v1"],
            _ => ["--version", "v2"]
        };
        var invocation = CliArguments.Parse(["--project", ".", name, .. fields]);
        Assert.Equal(CliMode.Workflow, invocation.Mode);
        Assert.Equal(stage, invocation.Request!.Stage);
        Assert.Equal(Path.GetFullPath("."), invocation.ProjectRoot);
    }

    [Fact]
    public void AllSupportedBuildParametersReachTheSharedRequest()
    {
        var invocation = CliArguments.Parse(["build", "--version", "trial", "--epochs", "6", "--batch-size", "3",
            "--patience", "2", "--seeds", "17,29", "--device", "cpu", "--context-epochs", "4",
            "--encoder-package", "path with spaces", "--project", "."]);
        Assert.Equal(new WorkflowRequest(WorkflowStage.Build, "trial", "cpu", 6, 3, 2, "17,29", 4,
            EncoderPackage: "path with spaces"), invocation.Request);
    }

    [Fact]
    public void BaselineAuditUsesOnlyAPreparedVersion()
    {
        var invocation = CliArguments.Parse(["check-baseline", "--version", "prepared"]);
        Assert.Equal(new WorkflowRequest(WorkflowStage.CheckBaseline, "prepared"), invocation.Request);
        Assert.Contains("审计", WorkflowDialog.Name(invocation.Request!.Stage));
        Assert.Contains("不训练", WorkflowDialog.Description(invocation.Request.Stage));
    }

    [Fact]
    public void RefinementUsesPinnedBaselineAndOnlyAcceptsContextTrainingOverrides()
    {
        var defaults = CliArguments.Parse(["refine", "--version", "prepared"]);
        Assert.Equal(new WorkflowRequest(WorkflowStage.Refine, "prepared"), defaults.Request);
        Assert.Equal("auto", defaults.Request!.Device);
        Assert.Equal(12, defaults.Request.ContextEpochs);
        var invocation = CliArguments.Parse(["refine", "--version", "prepared", "--device", "cpu",
            "--context-epochs", "6"]);
        Assert.Equal(defaults.Request with { Device = "cpu", ContextEpochs = 6 }, invocation.Request);
        Assert.Contains("增量", WorkflowDialog.Name(WorkflowStage.Refine));
        Assert.Contains("-generation", WorkflowDialog.Description(WorkflowStage.Refine));
        Assert.Contains("从头", WorkflowDialog.Name(WorkflowStage.Train));
        Assert.Contains("从头", WorkflowDialog.Name(WorkflowStage.Build));
    }

    [Fact]
    public void InformationalCommandsDoNotCreateWorkflowRequests()
    {
        Assert.Equal(CliMode.Help, CliArguments.Parse(["--help"]).Mode);
        Assert.Equal(CliMode.Jobs, CliArguments.Parse(["jobs"]).Mode);
        Assert.Equal(CliMode.Workspace, CliArguments.Parse(["workspace"]).Mode);
        Assert.Equal("v1", CliArguments.Parse(["report", "v1"]).Identifier);
        Assert.Equal(CliMode.RunReport, CliArguments.Parse(["run-report", "v1"]).Mode);
        var preview = CliArguments.Parse(["preview", "--ass", "a.ass", "--mapping-profile", "m.json"]);
        Assert.Equal(CliMode.Preview, preview.Mode);
        Assert.Equal("a.ass", preview.Import!.AssPath);
        Assert.Null(preview.Import.AudioStreamIndex);
        Assert.Equal("job-id", CliArguments.Parse(["cancel", "job-id"]).Identifier);
        var logs = CliArguments.Parse(["logs", "job-id", "--lines", "50"]);
        Assert.Equal(CliMode.Logs, logs.Mode);
        Assert.Equal(50, logs.Lines);
        Assert.Null(logs.Request);
    }

    [Fact]
    public void ProfilesListsTheCatalogOrInspectsOneAssWithoutStartingAnImport()
    {
        var list = CliArguments.Parse(["profiles"]);
        Assert.Equal(CliMode.Profiles, list.Mode);
        Assert.Null(list.Import);
        var inspect = CliArguments.Parse(["profiles", "--project", ".", "--ass", "my song.ass"]);
        Assert.Equal(CliMode.Profiles, inspect.Mode);
        Assert.Equal(Path.GetFullPath("."), inspect.ProjectRoot);
        Assert.Equal("my song.ass", inspect.Import!.AssPath);
        Assert.Null(inspect.Import.MappingProfile);
        Assert.Null(inspect.Request);
    }

    [Theory]
    [InlineData("profiles --ass")]
    [InlineData("profiles --ass --invalid")]
    [InlineData("profiles --ass a.ass --ass b.ass")]
    [InlineData("profiles --mapping-profile file.json")]
    [InlineData("logs")]
    [InlineData("logs id --lines -5")]
    [InlineData("cancel first second")]
    [InlineData("jobs --device cpu")]
    [InlineData("check-baseline")]
    [InlineData("check-baseline --version v --device cpu")]
    [InlineData("check-baseline --version v --context-epochs 1")]
    [InlineData("refine")]
    [InlineData("refine --version v --base-version other")]
    [InlineData("refine --version v --batch-size 3")]
    [InlineData("refine --version v --seeds 123")]
    [InlineData("refine --version v --epochs 6")]
    [InlineData("refine --version v --context-epochs 0")]
    [InlineData("refine --version v --encoder-package alternate")]
    [InlineData("train --version one --version two")]
    [InlineData("train --version one --epochs 0")]
    [InlineData("report")]
    [InlineData("preview --video sample.mp4")]
    [InlineData("preview --mapping-profile file.json")]
    [InlineData("preview --ass corrected.ass --replace-ass")]
    [InlineData("train-context --version v2")]
    [InlineData("train --version")]
    [InlineData("train --unknown argument")]
    [InlineData("--project one jobs --project two")]
    [InlineData("import --audio-stream-index -1")]
    [InlineData("import --fully-checked --checked-ranges selection.json")]
    [InlineData("not-a-command")]
    public void RejectsUnknownAmbiguousOrIncompleteCommands(string command)
    {
        Assert.Throws<ArgumentException>(() => CliArguments.Parse(command.Split(' ')));
    }
}
