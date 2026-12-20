using AegiNext.Koumori.Tools.Core;
using AegiNext.Koumori.Tools.Desktop;
using AegiNext.Koumori.Tools.Desktop.ViewModels;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Headless.XUnit;
using Avalonia.VisualTree;

namespace AegiNext.Koumori.Tools.Tests.Desktop;

public sealed class ManagementTests : IDisposable
{
    private readonly string root = Directory.CreateTempSubdirectory("koumori-ui-").FullName;

    [AvaloniaFact]
    public async Task AllPagesRenderAndOpeningDoesNotStartTasks()
    {
        var vm = CreateWorkspace();
        var window = new MainWindow { DataContext = vm };
        try
        {
            window.Show();
            await vm.RefreshCommand.ExecuteAsync(null);
            Assert.Single(vm.Samples);
            Assert.Equal(1, vm.Report?.PairCount);
            Assert.False(vm.IsBusy);
            Assert.Empty(vm.Jobs);
            foreach (var page in vm.Pages)
            {
                vm.ActivePage = page;
                using var frame = window.CaptureRenderedFrame();
                Assert.NotNull(frame);
            }
            Assert.False(Directory.Exists(Path.Combine(root, "artifacts", "workflow")));
        }
        finally
        {
            window.Close();
        }
    }

    [AvaloniaFact]
    public async Task PhraseReviewKeepsSelectionAndRefreshesTheWholeRecordingRevision()
    {
        var vm = CreateWorkspace();
        foreach (var version in new[] { "prepared1", "prepared2" })
        {
            var directory = Directory.CreateDirectory(Path.Combine(root, "artifacts", "prepared", version));
            File.WriteAllText(Path.Combine(directory.FullName, "corpus.json"), "{}");
        }
        var window = new MainWindow { DataContext = vm, Width = 1060, Height = 700 };
        try
        {
            window.Show();
            await vm.RefreshCommand.ExecuteAsync(null);
            vm.ActivePage = vm.Pages.Single(page => page.Key == "phrases");
            vm.PhraseVersion = "prepared1";
            var row = new PhraseCase("1", "rec", "片段", Path.Combine(root, "a.wav"), "split",
                1.1m, 3.2m, 2.1m, 0, 6, 2, [new(1.1m, 2), new(2.1m, 3)], "a", null, "singing", "boundary");
            var second = row with
            {
                Id = "2", Kind = "miss", Start = 3.3m, End = 5, Time = 4, Domain = "speech", Action = "interval"
            };
            var large = Enumerable.Range(1, 4_000).Select(i => row with { Id = $"case-{i}" }).ToArray();
            vm.SetPhrases(new("prepared1", large));
            using var largeFrame = window.CaptureRenderedFrame();
            Assert.NotNull(largeFrame);
            var rendered = window.GetVisualDescendants().OfType<ListBoxItem>().Count(item => item.DataContext is PhraseItem);
            Assert.InRange(rendered, 1, large.Length - 1);
            vm.SetPhrases(new("prepared1", [row, second]));
            Assert.Equal(2, vm.PhraseRows.Count);
            Assert.Equal(1.1m, vm.PhraseStart);
            using var frame = window.CaptureRenderedFrame();
            Assert.NotNull(frame);
            vm.SetPhrases(new("prepared1", [row with { Revision = "b", Decision = "join" }, second with { Revision = "b" }]));
            Assert.Single(vm.PhraseRows);
            Assert.Equal("2", vm.SelectedPhrase?.Source.Id);
            Assert.Equal("b", vm.SelectedPhrase?.Source.Revision);
            Assert.Equal(3.3m, vm.PhraseStart);
            vm.PhrasePendingOnly = false;
            vm.PhraseSearch = "split";
            Assert.Equal("1", Assert.Single(vm.PhraseRows).Source.Id);
            vm.PhraseSearch = "对白 区间";
            Assert.Equal("2", Assert.Single(vm.PhraseRows).Source.Id);
            vm.PhraseSearch = "演唱 断点";
            Assert.Equal("1", Assert.Single(vm.PhraseRows).Source.Id);
            vm.PhraseStart = 5;
            await vm.ReviewPhraseCommand.ExecuteAsync("acoustic");
            Assert.True(vm.HasError);
            Assert.Contains("结束", vm.Notice);
            vm.PhraseVersion = "prepared2";
            vm.SetPhrases(new("prepared1", [row]));
            Assert.Empty(vm.PhraseRows);
            Assert.Null(vm.SelectedPhrase);
            Assert.Empty(vm.Jobs);
        }
        finally
        {
            window.Close();
        }
    }

    [AvaloniaFact]
    public async Task BlindReviewClearsModelSuggestionsAndBoundaryExperimentsStayOffline()
    {
        var vm = CreateWorkspace();
        await vm.RefreshCommand.ExecuteAsync(null);
        vm.PhraseVersion = "v";
        var row = new PhraseCase("id", "rec", "演唱", Path.Combine(root, "sample.wav"), "late_end",
            1, 2, 1.5m, 0, 3, 2, [new(1.05m, 2.2m)], "a", null, SuggestedEnd: 1.96m,
            Representative: true, SourceGroupId: "group", AnnotationCount: 6, UsableEdges: 9);
        var extra = row with { Id = "second", Representative = false };
        var other = extra with { Id = "third", SourceGroupId = "other", AnnotationCount = 2, UsableEdges = 3 };
        vm.SetPhrases(new("v", [row, extra, other]));
        Assert.Equal(3, vm.PhraseSources.Count);
        var selected = Assert.Single(vm.PhraseSources, item => item.Group == "group");
        Assert.Contains("6", selected.Summary);
        Assert.Contains("9", selected.Summary);
        vm.SelectedSource = selected;
        Assert.Equal(2, vm.PhraseRows.Count);
        vm.SetPhrases(new("v", [row, extra, other]));
        Assert.Equal("group", vm.SelectedSource?.Group);
        vm.RepresentativesOnly = true;
        Assert.Single(vm.PhraseRows);
        Assert.True(vm.SelectedPhrase?.HasSuggestion);
        vm.PhraseStart = 1.12m;
        vm.UseSuggestionCommand.Execute(null);
        Assert.Equal(1.12m, vm.PhraseStart);
        Assert.Equal(1.96m, vm.PhraseEnd);
        vm.NudgePhraseCommand.Execute("end+");
        Assert.Equal(1.97m, vm.PhraseEnd);
        vm.BlindReview = true;
        Assert.Null(vm.SelectedPhrase);
        Assert.Empty(vm.PhraseSources);
        vm.SetPhrases(new("v", [row]));
        Assert.Empty(vm.PhraseRows);
        var blind = row with
        {
            Blind = true, Representative = false, Kind = "blind", SuggestedEnd = null,
            Predicted = [], Split = "validation"
        };
        var trainingWindow = blind with { Id = "train-window", Split = "train", SourceGroupId = "train-group" };
        vm.SetPhrases(new("v", [blind, trainingWindow]));
        Assert.Single(vm.PhraseRows);
        Assert.False(vm.SelectedPhrase?.HasSuggestion);
        Assert.Contains("验证集", vm.SelectedPhrase?.Kind);
        Assert.Contains("9", vm.SelectedPhrase?.Progress);
        vm.BlindSplit = "训练集";
        Assert.Equal("train-window", Assert.Single(vm.PhraseRows).Source.Id);
        Assert.Equal("train-group", vm.PhraseSources[1].Group);
        vm.BlindSplit = "全部";
        Assert.Equal(2, vm.PhraseRows.Count);
        foreach (var stage in vm.Stages.Where(item => item.Value is WorkflowStage.BoundaryAudit
                     or WorkflowStage.BoundaryTrain or WorkflowStage.BoundaryEvaluate))
        {
            vm.Stage = stage;
            Assert.True(vm.UsesBaseline);
            Assert.False(vm.UsesBatchSize);
            Assert.Equal(stage.Value == WorkflowStage.BoundaryTrain, vm.UsesDevice);
            Assert.Equal(stage.Value == WorkflowStage.BoundaryEvaluate, vm.EvaluatingExperiment);
        }
        Assert.Empty(vm.Jobs);
    }

    [AvaloniaFact]
    public void RankingStagesUseThePreparedVersionAndExposeOnlyApplicableControls()
    {
        var vm = CreateWorkspace();
        vm.Stage = Assert.Single(vm.Stages, item => item.Value == WorkflowStage.RankTrain);
        Assert.Equal("候选排序训练", vm.Stage.Title);
        Assert.False(vm.EvaluatingExperiment);
        Assert.True(vm.UsesBaseline);
        Assert.True(vm.UsesDevice);
        Assert.False(vm.UsesBatchSize);
        Assert.False(vm.BaseOptions);
        vm.PreparedVersion = "prepared";
        Assert.Equal("先提取上下文", vm.StartLabel);
        var context = Directory.CreateDirectory(Path.Combine(root, "artifacts", "context", "prepared"));
        File.WriteAllText(Path.Combine(context.FullName, "corpus.json"), "{}");
        Assert.Equal("开始排序训练", vm.StartLabel);
        vm.Stage = Assert.Single(vm.Stages, item => item.Value == WorkflowStage.RankEvaluate);
        Assert.Equal("候选排序评测", vm.Stage.Title);
        Assert.True(vm.EvaluatingExperiment);
        Assert.True(vm.UsesBaseline);
        Assert.False(vm.UsesDevice);
        Assert.False(vm.UsesBatchSize);
        Assert.Equal("开始排序评测", vm.StartLabel);
        vm.ExperimentTrial = "0123456789abcdef0123456789abcdef";
        vm.Stage = Assert.Single(vm.Stages, item => item.Value == WorkflowStage.BoundaryEvaluate);
        Assert.Empty(vm.ExperimentTrial);
        vm.ExperimentTrial = "0123456789abcdef0123456789abcdef";
        vm.PreparedVersion = "another";
        Assert.Empty(vm.ExperimentTrial);
        foreach (var stage in vm.Stages.Where(item => item.Value is WorkflowStage.RankTrain or WorkflowStage.RankEvaluate))
        {
            var job = new JobItem(new("id", new(stage.Value, "prepared"), JobState.Succeeded,
                DateTimeOffset.UtcNow, null, 0, "log", "done", 1));
            Assert.Equal(stage.Title, job.Name);
            Assert.Equal("实验完成", job.Status);
        }
        Assert.Empty(vm.Jobs);
    }

    [AvaloniaTheory]
    [InlineData(WorkflowStage.VocalTrain, WorkflowStage.VocalEvaluate, "声学起止", "排序实验编号", "声学实验编号")]
    [InlineData(WorkflowStage.PairTrain, WorkflowStage.PairEvaluate, "成对换气", "声学实验编号", "换气实验编号")]
    [InlineData(WorkflowStage.RepairTrain, WorkflowStage.RepairEvaluate, "断句修复", "换气实验编号", "修复实验编号")]
    [InlineData(WorkflowStage.ReleaseTrain, WorkflowStage.ReleaseEvaluate, "收声", "断句修复实验编号", "收声实验编号")]
    [InlineData(WorkflowStage.DualTrain, WorkflowStage.DualEvaluate, "双时间", "收声实验编号", "双时间实验编号")]
    [InlineData(WorkflowStage.InternalTrain, WorkflowStage.InternalEvaluate, "句内断句", "双时间实验编号", "句内断句实验编号")]
    public void LinkedExperimentsUseSeparateTrialFamilies(
        WorkflowStage train, WorkflowStage replay, string family, string inputLabel, string outputLabel)
    {
        var vm = CreateWorkspace();
        vm.Stage = Assert.Single(vm.Stages, item => item.Value == train);
        Assert.Equal(family + "训练", vm.Stage.Title);
        Assert.True(vm.ShowsExperimentTrial);
        Assert.Equal(inputLabel, vm.ExperimentTrialLabel);
        Assert.False(vm.EvaluatingExperiment);
        Assert.True(vm.UsesBaseline);
        Assert.True(vm.UsesDevice);
        Assert.False(vm.UsesBatchSize);
        vm.PreparedVersion = "prepared";
        Assert.Equal("先提取上下文", vm.StartLabel);
        var context = Directory.CreateDirectory(Path.Combine(root, "artifacts", "context", "prepared"));
        File.WriteAllText(Path.Combine(context.FullName, "corpus.json"), "{}");
        Assert.Equal("开始" + family + "训练", vm.StartLabel);
        vm.ExperimentTrial = Guid.NewGuid().ToString("N");
        vm.Stage = Assert.Single(vm.Stages, item => item.Value == replay);
        Assert.Equal(family + "评测", vm.Stage.Title);
        Assert.True(vm.ShowsExperimentTrial);
        Assert.Equal(outputLabel, vm.ExperimentTrialLabel);
        Assert.Equal("开始" + family + "评测", vm.StartLabel);
        Assert.True(vm.EvaluatingExperiment);
        Assert.True(vm.UsesBaseline);
        Assert.False(vm.UsesDevice);
        Assert.Empty(vm.ExperimentTrial);
        foreach (var stage in vm.Stages.Where(item => item.Value == train || item.Value == replay))
        {
            var job = new JobItem(new("id", new(stage.Value, "prepared"), JobState.Succeeded,
                DateTimeOffset.UtcNow, null, 0, "log", "done", 1));
            Assert.Equal(stage.Title, job.Name);
            Assert.Equal("实验完成", job.Status);
        }
        Assert.Empty(vm.Jobs);
    }

    [AvaloniaFact]
    public void CpuFirstExperimentsKeepIndependentDeviceChoices()
    {
        var vm = CreateWorkspace();
        vm.Device = "mps";
        (WorkflowStage Stage, string Device)[] choices =
        [
            (WorkflowStage.PairTrain, "auto"),
            (WorkflowStage.RepairTrain, "cuda"),
            (WorkflowStage.ReleaseTrain, "mps"),
            (WorkflowStage.DualTrain, "auto"),
            (WorkflowStage.InternalTrain, "cuda")
        ];
        foreach (var (stage, device) in choices)
        {
            vm.Stage = Assert.Single(vm.Stages, item => item.Value == stage);
            Assert.Equal("cpu", vm.TrainingDevice);
            vm.TrainingDevice = device;
            Assert.Equal("mps", vm.Device);
        }
        vm.Stage = Assert.Single(vm.Stages, item => item.Value == WorkflowStage.VocalTrain);
        Assert.Equal("mps", vm.TrainingDevice);
        vm.TrainingDevice = "cpu";
        foreach (var (stage, device) in choices)
        {
            vm.Stage = Assert.Single(vm.Stages, item => item.Value == stage);
            Assert.Equal(device, vm.TrainingDevice);
        }
        Assert.Empty(vm.Jobs);
    }

    [AvaloniaFact]
    public async Task FiltersCoverageAndRejectsAnUnconfirmedImport()
    {
        var vm = CreateWorkspace();
        await vm.RefreshCommand.ExecuteAsync(null);
        vm.IssuesOnly = true;
        Assert.Single(vm.Rows);
        vm.Search = "no match";
        Assert.Empty(vm.Rows);
        Assert.Empty(vm.Samples);
        vm.Search = "测试";
        Assert.Single(vm.Rows);
        await vm.ImportCommand.ExecuteAsync(null);
        Assert.True(vm.HasError);
        Assert.False(vm.IsBusy);
        Assert.False(Directory.Exists(Path.Combine(root, "artifacts", "workflow")));
    }

    [AvaloniaFact]
    public async Task RechecksInputsBeforePreparingAndCanOpenPendingSourceForReview()
    {
        var vm = CreateWorkspace();
        await vm.RefreshCommand.ExecuteAsync(null);
        File.WriteAllText(Path.Combine(root, "artifacts", "analyses", "v1", "analysis.json"), $$"""
            {"valid":true,"pair_count":1,"partial_pairs":1,
             "input_identity":{"source_manifest_sha256":"{{vm.Snapshot.ManifestHash}}","config_sha256":"{{vm.Snapshot.ConfigHash}}"},
             "recordings":[{"title":"测试","ass":"v.ass","completeness":"partial","pending_events":1,
             "pending":[{"line":5,"start":1.1,"end":2,"reason":"mapping_conflict","source":{"style":"A","text":"示例"} }] }]}
            """);
        await vm.RefreshCommand.ExecuteAsync(null);
        Assert.True(vm.CanPrepare);
        vm.SelectedRow = Assert.Single(vm.Rows);
        Assert.Contains("规则冲突", Assert.Single(vm.SelectedRow.Issues));
        vm.ReviewRowCommand.Execute(null);
        Assert.True(vm.Importing);
        Assert.Equal(Path.Combine(root, "data", "source", "v.ass"), vm.AssPath);
        Assert.Equal(0, vm.CoverageIndex);
        Assert.False(vm.ReplaceAss);
        File.WriteAllText(Path.Combine(root, "configs", "corpus.json"), """{"workers":2}""");
        await vm.PrepareCommand.ExecuteAsync(null);
        Assert.False(vm.CanPrepare);
        Assert.True(vm.HasError);
        Assert.Empty(vm.Jobs);
    }

    [AvaloniaFact]
    public async Task RuleChangesAreExplicitAndRoundTripThroughTheDesktop()
    {
        var vm = CreateWorkspace();
        vm.SelectedPreview = new("A", "B", "", 4, "原句", "unmapped",
            new("A", "B", "", "示例", "speech", "zh", "primary", false));
        Assert.Empty(vm.Rules);
        Assert.Equal("pending", vm.Usage);
        vm.Usage = "primary";
        vm.Actor = "*";
        vm.ApplyRuleCommand.Execute(null);
        Assert.True(vm.RulesChanged);
        Assert.Null(Assert.Single(vm.Rules).Actor);
        var path = Path.Combine(root, "模板.json");
        await vm.SaveMappingAsync(path);
        Assert.False(vm.HasError);
        Assert.Equal(path, vm.ProfilePath);
        vm.ClearRulesCommand.Execute(null);
        Assert.True(File.Exists(path));
        vm.ProfilePath = path;
        await vm.ScanCommand.ExecuteAsync(null);
        Assert.Equal("示例", Assert.Single(vm.Rules).Role);
        Assert.False(vm.RulesChanged);
    }

    [AvaloniaFact]
    public async Task PinnedWorkspaceChecksBaselineAndExtractsMissingContextBeforeExplicitRefinement()
    {
        CreateWorkspace();
        var model = Directory.CreateDirectory(Path.Combine(root, "artifacts", "model"));
        File.WriteAllText(Path.Combine(model.FullName, "manifest.json"), """{"modelVersion":"stable"}""");
        File.WriteAllText(Path.Combine(root, "data", "generation.json"), """{"baseline":"stable"}""");
        var prepared = Directory.CreateDirectory(Path.Combine(root, "artifacts", "prepared", "current"));
        File.WriteAllText(Path.Combine(prepared.FullName, "corpus.json"), "{}");
        File.WriteAllText(Path.Combine(root, "scripts", "koumori.ps1"), "Write-Output ($args -join '|')");
        var vm = new ShellViewModel(root);
        await vm.RefreshCommand.ExecuteAsync(null);
        Assert.True(vm.Refining);
        Assert.Equal("current", vm.PreparedVersion);
        Assert.Empty(vm.Jobs);
        await vm.CheckBaselineCommand.ExecuteAsync(null);
        Assert.Contains("CheckBaseline|-Version|current", File.ReadAllText(Assert.Single(vm.Jobs).Source.LogPath));
        Assert.Equal("先提取上下文", vm.StartLabel);
        await vm.TrainCommand.ExecuteAsync(null);
        Assert.Contains(vm.Jobs, job => File.ReadAllText(job.Source.LogPath).Contains("Context|-Version|current"));
        Assert.DoesNotContain(vm.Jobs, job => File.ReadAllText(job.Source.LogPath).Contains("Refine|-Version"));
        var context = Directory.CreateDirectory(Path.Combine(root, "artifacts", "context", "current"));
        File.WriteAllText(Path.Combine(context.FullName, "corpus.json"), "{}");
        await vm.RefreshCommand.ExecuteAsync(null);
        Assert.Equal("开始增量训练", vm.StartLabel);
        await vm.TrainCommand.ExecuteAsync(null);
        Assert.Contains(vm.Jobs, job => File.ReadAllText(job.Source.LogPath).Contains("Refine|-Version|current"));
    }

    [AvaloniaFact]
    public async Task TrainingStartsOnlyForTheConfiguredPreparedVersion()
    {
        var vm = CreateWorkspace();
        await vm.RefreshCommand.ExecuteAsync(null);
        vm.Version = "test-run";
        await vm.TrainCommand.ExecuteAsync(null);
        Assert.True(vm.HasError);
        Assert.Empty(vm.Jobs);
        var directory = Directory.CreateDirectory(Path.Combine(root, "artifacts", "prepared", vm.Version));
        File.WriteAllText(Path.Combine(directory.FullName, "corpus.json"), "{}");
        File.WriteAllText(Path.Combine(root, "scripts", "koumori.ps1"), "Write-Output ($args -join '|')");
        await vm.RefreshCommand.ExecuteAsync(null);
        vm.Epochs = 2;
        vm.BatchSize = 3;
        vm.Device = "cpu";
        await vm.TrainCommand.ExecuteAsync(null);
        Assert.False(vm.HasError, vm.Notice);
        var job = Assert.Single(vm.Jobs);
        Assert.False(job.Running);
        Assert.Contains("Train|-Version|test-run|-Device|cpu|-BatchSize|3", File.ReadAllText(job.Source.LogPath));
        Assert.Contains("-Epochs|2", File.ReadAllText(job.Source.LogPath));
    }

    private ShellViewModel CreateWorkspace()
    {
        Directory.CreateDirectory(Path.Combine(root, "configs"));
        Directory.CreateDirectory(Path.Combine(root, "scripts"));
        Directory.CreateDirectory(Path.Combine(root, "data"));
        Directory.CreateDirectory(Path.Combine(root, "artifacts", "analyses", "v1"));
        File.WriteAllText(Path.Combine(root, "scripts", "koumori.ps1"), "exit 1");
        File.WriteAllText(Path.Combine(root, "configs", "corpus.json"), "{}");
        File.WriteAllText(Path.Combine(root, "data", "source-manifest.json"),
            """{"items":[{"display_title":"测试","video_path":"v.m4a","ass_path":"v.ass","completeness":"partial"}]}""");
        File.WriteAllText(Path.Combine(root, "artifacts", "analyses", "v1", "analysis.json"),
            """{"valid":true,"pair_count":1,"partial_pairs":1,"recordings":[{"title":"测试","completeness":"partial"}]}""");
        return new(root);
    }

    public void Dispose()
    {
        Directory.Delete(root, true);
    }
}
