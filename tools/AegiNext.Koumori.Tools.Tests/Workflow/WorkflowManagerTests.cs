using System.Diagnostics;
using System.Text.Json.Nodes;
using AegiNext.Koumori.Tools.Core;

namespace AegiNext.Koumori.Tools.Tests.Workflow;

public sealed class WorkflowManagerTests : IDisposable
{
    private readonly DirectoryInfo root = Directory.CreateTempSubdirectory("koumori 工作流 ");

    public WorkflowManagerTests()
    {
        Directory.CreateDirectory(Path.Combine(root.FullName, "scripts"));
        Directory.CreateDirectory(Path.Combine(root.FullName, "configs"));
        File.WriteAllText(Path.Combine(root.FullName, "configs", "corpus.json"), "{}");
        Script("Write-Output ($args -join '|')");
    }

    [Fact]
    public void BoundaryCompletionReportsOnlyTheWorkPerformed()
    {
        var audit = new WorkflowProgress(new(WorkflowStage.BoundaryAudit, "v"));
        audit.Parse("""{"status":"audited"}""");
        Assert.Contains("审计", audit.Completion);
        Assert.DoesNotContain("训练", audit.Completion);
        var evaluate = new WorkflowProgress(new(WorkflowStage.BoundaryEvaluate, "v"));
        evaluate.Parse("""{"status":"parent_retained","recomputed":true}""");
        Assert.Contains("重算", evaluate.Completion);
        Assert.Contains("保留原父模型", evaluate.Completion);
        Assert.DoesNotContain("训练", evaluate.Completion);
        var training = new WorkflowProgress(new(WorkflowStage.BoundaryTrain, "v"));
        training.Parse("""{"status":"validation_candidate"}""");
        Assert.Contains("实验", training.Completion);
        Assert.Contains("未安装", training.Completion);
        Assert.DoesNotContain("重算", training.Completion);
    }

    [Fact]
    public void RankingUsesTheActualWorkerStagesAndNeverClaimsAnInstallation()
    {
        var training = new WorkflowProgress(new(WorkflowStage.RankTrain, "v"));
        Assert.Contains("65", training.Parse("Reading 65 frozen training recordings", true)?.Message);
        Assert.Contains("29", training.Parse("Training phrase ranker, seed 29", true)?.Message);
        Assert.Contains("回放", training.Parse("Validation selection complete. Replaying all arms with the fixed primary seed", true)?.Message);
        Assert.Null(training.Parse("Training phrase ranker, seed unknown", true));
        Assert.Null(training.Parse("""{"status":"parent_retained","recomputed":true}""", true));
        Assert.DoesNotContain("保留原父模型", training.Completion);
        training.Parse("""{"status":"parent_retained","selected":null,"installed":false,"seeds_passed":{"R1":0,"R2":0}}""");
        Assert.Contains("候选排序训练", training.Completion);
        Assert.Contains("未安装", training.Completion);
        Assert.Contains("保留原父模型", training.Completion);
        var evaluate = new WorkflowProgress(new(WorkflowStage.RankEvaluate, "v"));
        Assert.Null(evaluate.Parse("Training phrase ranker, seed 29", true));
        evaluate.Parse("""{"status":"parent_retained","recomputed":true,"installed":false}""");
        Assert.Contains("排序评测已重算", evaluate.Completion);
        Assert.Contains("未安装", evaluate.Completion);
        Assert.DoesNotContain("训练", evaluate.Completion);
    }

    [Theory]
    [InlineData(WorkflowStage.VocalTrain, WorkflowStage.VocalEvaluate, "vocal detector", "声学起止")]
    [InlineData(WorkflowStage.PairTrain, WorkflowStage.PairEvaluate, "pause classifier", "成对换气")]
    [InlineData(WorkflowStage.RepairTrain, WorkflowStage.RepairEvaluate, "repair model", "断句修复")]
    [InlineData(WorkflowStage.ReleaseTrain, WorkflowStage.ReleaseEvaluate, "release model", "收声")]
    [InlineData(WorkflowStage.DualTrain, WorkflowStage.DualEvaluate, "dual model", "双时间")]
    [InlineData(WorkflowStage.InternalTrain, WorkflowStage.InternalEvaluate, "internal model", "句内断句")]
    public void LinkedProgressDistinguishesReconstructionTrainingAndReplay(
        WorkflowStage train, WorkflowStage replay, string model, string name)
    {
        var training = new WorkflowProgress(new(train, "v"));
        Assert.Contains("65", training.Parse("Reading 65 frozen training recordings", true)?.Message);
        var ranker = training.Parse("Reconstructing frozen ranker", true);
        if (train is WorkflowStage.VocalTrain or WorkflowStage.PairTrain)
        {
            Assert.Contains("R2", ranker?.Message);
        }
        else
        {
            Assert.Null(ranker);
        }
        var detector = training.Parse("Reconstructing frozen vocal detector", true);
        if (train == WorkflowStage.PairTrain)
        {
            Assert.Contains("声学起止", detector?.Message);
        }
        else
        {
            Assert.Null(detector);
        }
        string[] models =
        [
            "vocal detector", "pause classifier", "repair model", "release model", "dual model",
            "internal model", "phrase ranker"
        ];
        foreach (var other in models)
        {
            if (other != model)
            {
                Assert.Null(training.Parse($"Training {other}, seed 17", true));
            }
        }
        Assert.Contains("17", training.Parse($"Training {model}, seed 17", true)?.Message);
        Assert.Contains(name, training.Parse($"Training {model}, seed 29", true)?.Message);
        Assert.Contains("回放", training.Parse("Validation selection complete. Replaying all arms with the fixed primary seed", true)?.Message);
        Assert.Null(training.Parse($"Training {model}, seed invalid", true));
        training.Parse("""{"status":"parent_retained","selected":null,"installed":false}""");
        Assert.Contains(name + "训练", training.Completion);
        Assert.Contains("保留原父模型", training.Completion);
        Assert.Contains("未安装", training.Completion);
        var evaluate = new WorkflowProgress(new(replay, "v"));
        Assert.Null(evaluate.Parse($"Training {model}, seed 17", true));
        Assert.Null(evaluate.Parse("Reconstructing frozen ranker", true));
        Assert.DoesNotContain("重算", evaluate.Completion);
        evaluate.Parse("""{"status":"parent_retained","recomputed":true,"installed":false}""");
        Assert.Contains(name + "评测已重算", evaluate.Completion);
        Assert.Contains("未安装", evaluate.Completion);
        Assert.DoesNotContain("训练", evaluate.Completion);
        var ranking = new WorkflowProgress(new(WorkflowStage.RankTrain, "v"));
        Assert.Null(ranking.Parse("Training vocal detector, seed 43", true));
        Assert.Null(ranking.Parse("Reconstructing frozen ranker", true));
    }

    [Fact]
    public void TelemetryDefaultsToOffInPythonChildrenAndHonorsExplicitOverrides()
    {
        const string KEY = "ORT_DISABLE_TELEMETRY";
        var parent = Environment.GetEnvironmentVariable(KEY);
        var info = new ProcessStartInfo();
        info.Environment.Remove(KEY);
        ProjectProcess.ConfigurePythonEnvironment(info);
        Assert.Equal("1", info.Environment[KEY]);
        info.Environment[KEY] = "0";
        ProjectProcess.ConfigurePythonEnvironment(info);
        Assert.Equal("0", info.Environment[KEY]);
        var tools = root.CreateSubdirectory(OperatingSystem.IsWindows() ? ".venv/Scripts" : ".venv/bin");
        File.WriteAllText(Path.Combine(tools.FullName, OperatingSystem.IsWindows() ? "python.exe" : "python"), "");
        foreach (var stage in new[] { WorkflowStage.BoundaryEvaluate, WorkflowStage.Train })
        {
            var command = WorkflowCommand.Build(root.FullName, new(stage, "v"));
            Assert.Equal(parent ?? "1", command.Environment[KEY]);
        }
        Assert.Equal(parent, Environment.GetEnvironmentVariable(KEY));
    }

    [Fact]
    public async Task ValidatesBeforeLaunchingAnyScript()
    {
        var manager = new WorkflowManager(root.FullName);
        var valid = new WorkflowRequest(WorkflowStage.Build, "v1");
        foreach (var request in new[]
        {
            valid with { Stage = (WorkflowStage)99 },
            valid with { Version = "v1/../../outside" },
            valid with { Version = "v1\n" },
            valid with { Version = new string('a', 57) },
            valid with { Epochs = 0 },
            valid with { BatchSize = 1025 },
            valid with { Patience = 10001 },
            valid with { ContextEpochs = 0 },
            valid with { Device = "cpu -WhatIf" },
            valid with { Seeds = "-1" },
            valid with { Seeds = "1,01" },
            valid with { Seeds = "4294967296" },
            valid with { Seeds = "17,29;Install" },
            valid with { Stage = WorkflowStage.TrainContext, BaseVersion = "V1" },
            valid with { Stage = WorkflowStage.TrainContext, BaseVersion = null }
        })
        {
            await Assert.ThrowsAnyAsync<ArgumentException>(() =>
                manager.RunAsync(request, cancellationToken: TestContext.Current.CancellationToken));
        }
        Assert.Empty(manager.ListJobs());
        Assert.False(manager.Cancel("../other"));
        Assert.ThrowsAny<ArgumentException>(() => manager.ReadLog("../other"));
    }

    [Fact]
    public async Task CheckingARegisteredBaselineIsDistinctFromStartingRefinement()
    {
        var token = TestContext.Current.CancellationToken;
        var manager = new WorkflowManager(root.FullName);
        var request = new WorkflowRequest(WorkflowStage.CheckBaseline, "fresh", "cpu", ContextEpochs: 5);
        var check = await manager.RunAsync(request, cancellationToken: token);
        var checkLog = manager.ReadLog(check.Id);
        Assert.Contains("CheckBaseline|-Version|fresh", checkLog);
        Assert.DoesNotContain("-Device", checkLog);
        var refine = await manager.RunAsync(request with { Stage = WorkflowStage.Refine }, cancellationToken: token);
        var log = manager.ReadLog(refine.Id);
        Assert.Contains("Refine|-Version|fresh|-Device|cpu|-ContextEpochs|5", log);
        Assert.DoesNotContain("-Seeds", log);
        await Assert.ThrowsAsync<ArgumentException>(() => manager.RunAsync(
            request with { Stage = WorkflowStage.Refine, ContextEpochs = 13 }, cancellationToken: token));
    }

    [Fact]
    public async Task BuildUsesLiteralArgumentsAndCompleteOrderedLog()
    {
        var source = Directory.CreateDirectory(Path.Combine(root.FullName, "encoder ; $null & [中文]")).FullName;
        var manager = new WorkflowManager(root.FullName);
        var request = new WorkflowRequest(WorkflowStage.Build, "v1.2", "cpu", 12, 4, 7, "17,42", 6,
            EncoderPackage: source);
        var job = await manager.RunAsync(request, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(JobState.Succeeded, job.State);
        Assert.Equal(0, job.ExitCode);
        Assert.Equal(1d, job.Progress);
        var log = manager.ReadLog(job.Id);
        Assert.Contains("Build|-Version|v1.2", log);
        Assert.Contains("-Epochs|12", log);
        Assert.Contains("-Device|cpu", log);
        Assert.Contains("-ContextEpochs|6", log);
        Assert.Contains("-Seeds|17,42", log);
        Assert.Contains("-EncoderPackage|" + source, log);
        Assert.Equal(job, Assert.Single(new WorkflowManager(root.FullName).ListJobs()));
        Assert.False(manager.Cancel(job.Id));
    }

    [Fact]
    public async Task ReadsPendingCountsDuringAnalysis()
    {
        Script("""
            if ($env:KOUMORI_TOOLS_PROGRESS -ne '1') { exit 7 }
            Write-Output '{"event":"analysis","phase":"labels","completed":1,"total":3,"title":"联动","pending":4}'
            exit 8
            """);
        var manager = new WorkflowManager(root.FullName);
        var job = await manager.RunAsync(new(WorkflowStage.Analyze, "v1"), cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(8, job.ExitCode);
        Assert.Equal(7d / 9, job.Progress!.Value, 5);
        Assert.Contains("联动", manager.ReadLog(job.Id));
    }

    [Fact]
    public async Task TracksChildFailureAndReadsOnlyRequestedTailAcrossUtf8Blocks()
    {
        Script("""
            Write-Output ('前' * 20000)
            Write-Output '最后一条中文'
            [Console]::Error.WriteLine('出错了')
            exit 27
            """);
        var manager = new WorkflowManager(root.FullName);
        var job = await manager.RunAsync(new(WorkflowStage.Status), cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(JobState.Failed, job.State);
        Assert.Equal(27, job.ExitCode);
        Assert.Contains("出错了", manager.ReadLog(job.Id));
        Assert.Contains("最后一条中文", manager.ReadLog(job.Id));
        Assert.DoesNotContain("前", manager.ReadLog(job.Id, 1));
        Assert.Single(manager.ReadLog(job.Id, 1).Split(Environment.NewLine, StringSplitOptions.RemoveEmptyEntries));
    }

    [Fact]
    public async Task AnotherClientSeesProgressAndCancelsRunningTree()
    {
        Script("""
            $child = Start-Process (Get-Process -Id $PID).Path -ArgumentList '-NoProfile','-NonInteractive','-Command','Start-Sleep 60' -PassThru -NoNewWindow
            Set-Content -LiteralPath 'child.txt' -Value $child.Id
            Write-Output '{"event":"features","index":1,"total":4}'
            Start-Sleep 60
            """);
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        timeout.CancelAfter(TimeSpan.FromSeconds(15));
        var manager = new WorkflowManager(root.FullName);
        var peer = new WorkflowManager(root.FullName);
        var run = manager.RunAsync(new(WorkflowStage.Prepare, "v2"), cancellationToken: timeout.Token);
        try
        {
            WorkflowJob? running;
            do
            {
                await Task.Delay(25, timeout.Token);
                running = peer.ListJobs().SingleOrDefault();
            }
            while (running?.Progress is not > 0 && !run.IsCompleted);

            Assert.NotNull(running);
            Assert.Equal(JobState.Running, running.State);
            Assert.Equal(.25, running.Progress!.Value, 5);
            Assert.Contains("features", peer.ReadLog(running.Id));
            Assert.Throws<InvalidOperationException>(() => peer.AcquireWorkspaceLock());
            var childId = int.Parse(File.ReadAllText(Path.Combine(root.FullName, "child.txt")));
            using var child = Process.GetProcessById(childId);
            Assert.True(peer.Cancel(running.Id));
            var job = await run.WaitAsync(timeout.Token);
            Assert.Equal(JobState.Cancelled, job.State);
            Assert.False(peer.Cancel(job.Id));
            Assert.Equal(job, Assert.Single(peer.ListJobs()));
            await child.WaitForExitAsync(timeout.Token);
            using var next = peer.AcquireWorkspaceLock();
        }
        finally
        {
            await timeout.CancelAsync();
            await run;
        }
    }

    [Fact]
    public async Task MultiSeedTrainingPublishesLiveProgressAndHonorsCancellationToken()
    {
        Script("""
            Write-Output '容量检查'
            Write-Output 'uv "run" "koumori" "ml" "overfit"'
            Write-Output '基础训练'
            Write-Output 'uv "run" "koumori" "ml" "train"'
            Write-Output '模型导出'
            Write-Output 'uv "run" "koumori" "ml" "export-candidate"'
            Write-Output '容量检查'
            Write-Output '{"step":100,"loss":0.067}'
            Write-Output '基础训练'
            Write-Output '{"epoch":6,"seed":42,"validation_loss":0.018}'
            Start-Sleep 60
            """);
        var manager = new WorkflowManager(root.FullName);
        var observed = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(TestContext.Current.CancellationToken);
        timeout.CancelAfter(TimeSpan.FromSeconds(15));
        var progress = new Progress<string>(line =>
        {
            if (line.Contains("validation_loss", StringComparison.Ordinal))
            {
                observed.TrySetResult();
            }
        });
        var run = manager.RunAsync(new(WorkflowStage.Train, "v2", Seeds: "17,42", Epochs: 12), progress, timeout.Token);
        try
        {
            await observed.Task.WaitAsync(timeout.Token);
            var snapshot = Assert.Single(manager.ListJobs());
            Assert.Equal(JobState.Running, snapshot.State);
            Assert.Equal(1.75 / 3, snapshot.Progress!.Value, 5);
            Assert.Contains("6/12", snapshot.Message);
        }
        finally
        {
            await timeout.CancelAsync();
            await run;
        }
        Assert.Equal(JobState.Cancelled, (await run).State);
    }

    [Fact]
    public async Task ContextRunKeepsParentWhenBackendReportsNoNewCandidate()
    {
        Script("""
            Write-Output ($args -join '|')
            Write-Output '{'
            Write-Output '  "status": "parent_retained",'
            Write-Output '  "selected_epoch": 0'
            Write-Output '}'
            """);
        var manager = new WorkflowManager(root.FullName);
        var request = new WorkflowRequest(WorkflowStage.TrainContext, "v2", BaseVersion: "v1");
        var job = await manager.RunAsync(request, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(JobState.Succeeded, job.State);
        Assert.Contains("保留原父模型", job.Message);
        Assert.Contains("-BaseVersion|v1", manager.ReadLog(job.Id));
    }

    [Fact]
    public async Task PreCancelledRunDoesNotStartPowerShell()
    {
        Script("Set-Content -LiteralPath 'started.txt' -Value 'should never run'");
        var manager = new WorkflowManager(root.FullName);
        var job = await manager.RunAsync(new(WorkflowStage.Analyze, "v"), cancellationToken: new(true));
        Assert.Equal(JobState.Cancelled, job.State);
        Assert.False(File.Exists(Path.Combine(root.FullName, "started.txt")));
    }

    [Fact]
    public async Task ReopeningRecoversAbandonedJobsAndIgnoresInjectedLogPaths()
    {
        var manager = new WorkflowManager(root.FullName);
        var job = await manager.RunAsync(new(WorkflowStage.Status), cancellationToken: TestContext.Current.CancellationToken);
        var path = Path.ChangeExtension(job.LogPath, ".json");
        var json = JsonNode.Parse(File.ReadAllBytes(path))!.AsObject();
        json["state"] = "Running";
        json["finishedAt"] = null;
        json["processId"] = Environment.ProcessId;
        using var current = Process.GetCurrentProcess();
        json["processStartedAt"] = new DateTimeOffset(current.StartTime).ToUniversalTime();
        json["logPath"] = Path.Combine(root.FullName, "configs", "corpus.json");
        File.WriteAllText(path, json.ToJsonString());
        var peer = new WorkflowManager(root.FullName);
        Assert.Equal(JobState.Running, Assert.Single(peer.ListJobs()).State);
        Assert.Throws<InvalidOperationException>(() => peer.AcquireWorkspaceLock());
        Assert.False(peer.Cancel(job.Id));
        json["processStartedAt"] = DateTimeOffset.UnixEpoch;
        File.WriteAllText(path, json.ToJsonString());
        var restored = Assert.Single(peer.ListJobs());
        Assert.Equal(JobState.Interrupted, restored.State);
        Assert.NotNull(restored.FinishedAt);
        Assert.Null(restored.ExitCode);
        Assert.Equal(job.LogPath, restored.LogPath);
        Assert.DoesNotContain("{}", peer.ReadLog(job.Id));
        using var lease = peer.AcquireWorkspaceLock();
    }

    private void Script(string content)
    {
        File.WriteAllText(Path.Combine(root.FullName, "scripts", "koumori.ps1"), content);
    }

    public void Dispose()
    {
        root.Delete(true);
    }
}
