using AegiNext.Koumori.Tools.Desktop;
using AegiNext.Koumori.Tools.Desktop.ViewModels;
using Avalonia.Headless;
using Avalonia.Headless.XUnit;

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
