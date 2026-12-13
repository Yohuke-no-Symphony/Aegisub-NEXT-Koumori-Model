BeforeAll {
    $script:repository = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
    $script:modulePath = Join-Path $script:repository 'scripts/Koumori.Workflow.psm1'
    $script:workflowPath = Join-Path $script:repository 'scripts/koumori.ps1'
    $script:runnerPath = Join-Path $script:repository 'scripts/run.ps1'
    $script:powerShell = (Get-Command pwsh -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
    Import-Module $script:modulePath -Force

    function New-KoumoriTestProject
    {
        $directory = Join-Path $TestDrive ('project 空格 ' + [Guid]::NewGuid().ToString('N'))
        [IO.Directory]::CreateDirectory((Join-Path $directory 'configs')) | Out-Null
        [IO.File]::WriteAllText((Join-Path $directory 'configs/corpus.json'), '{"source_root":"../data/source","source_manifest":"../data/source-manifest.json"}')
        return $directory
    }

    function New-KoumoriTestOptions
    {
        return @{
            Version = 'workflow-test'
            Config = 'configs/corpus.json'
            Device = 'cpu'
            Seeds = '17,29,43'
            Epochs = 4
            Patience = 2
            BatchSize = 3
            BaseVersion = 'base-test'
            Video = 'imports/片段 $(literal) video.mp4'
            Ass = 'imports/片段 $(literal) checked.ass'
            Title = '同源字幕 $literal'
            Domain = 'mixed'
            FullyChecked = $true
            Package = 'artifacts/runs/candidate/package'
            Reviewer = 'project-owner'
            Reason = '已复核讲话与演唱片段，确认此版可用于本项目字幕制作。'
        }
    }

    function Get-KoumoriTestArgument
    {
        param([object]$Step, [string]$Name)
        $index = [Array]::IndexOf($Step.Arguments, $Name)
        if ($index -lt 0 -or $index + 1 -ge $Step.Arguments.Length)
        {
            throw "Missing argument $Name in $($Step.Description)"
        }
        return $Step.Arguments[$index + 1]
    }

    function Copy-KoumoriTestScripts
    {
        param([string]$Directory)
        $scripts = Join-Path $Directory 'scripts'
        [IO.Directory]::CreateDirectory($scripts) | Out-Null
        Copy-Item -LiteralPath @($script:modulePath, $script:workflowPath, $script:runnerPath) -Destination $scripts
        return $scripts
    }

    function New-KoumoriFailingUv
    {
        param([string]$Directory, [int]$ExitCode)
        [IO.Directory]::CreateDirectory($Directory) | Out-Null
        if ($IsWindows)
        {
            [IO.File]::WriteAllText((Join-Path $Directory 'uv.cmd'), "@echo off`r`nexit /b $ExitCode`r`n")
        }
        else
        {
            $path = Join-Path $Directory 'uv'
            [IO.File]::WriteAllText($path, "#!/bin/sh`nexit $ExitCode`n")
            [IO.File]::SetUnixFileMode($path, [IO.UnixFileMode]::UserRead -bor [IO.UnixFileMode]::UserWrite -bor [IO.UnixFileMode]::UserExecute)
        }
    }
}

Describe 'Koumori workflow command planning' {
    BeforeEach {
        $script:projectRoot = New-KoumoriTestProject
        $script:options = New-KoumoriTestOptions
    }

    It 'exports a single registered source to a separate directory without training' {
        $script:options.SourceMedia = 'folder/声音 $(literal).m4a'
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task ExportSegments -Options $script:options)
        $plan.Count | Should -Be 1
        $plan[0].Arguments | Should -Contain 'koumori.data.export_segments'
        Get-KoumoriTestArgument $plan[0] '--media' | Should -BeExactly $script:options.SourceMedia
        Get-KoumoriTestArgument $plan[0] '--output' | Should -Be (Join-Path $script:projectRoot 'artifacts/segments/workflow-test')
    }

    It 'checks the pinned baseline without training and forwards only explicit refinement parameters' {
        $check = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task CheckBaseline -Options $script:options)
        $check.Count | Should -Be 1
        $check[0].Arguments | Should -Contain 'koumori.ml.generation_workflow'
        $check[0].Arguments | Should -Not -Contain '--train'
        (Get-KoumoriTestArgument $check[0] '--version') | Should -Be 'workflow-test'
        $script:options.ContextEpochs = 5
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Refine -Options $script:options)
        $plan.Count | Should -Be 1
        $plan[0].Arguments | Should -Contain '--train'
        (Get-KoumoriTestArgument $plan[0] '--epochs') | Should -Be '5'
        (Get-KoumoriTestArgument $plan[0] '--device') | Should -Be 'cpu'
    }

    It 'plans Setup from the frozen dependency lock without running it' {
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Setup)

        $plan.Count | Should -Be 1
        $plan[0].Kind | Should -Be 'Command'
        $plan[0].Arguments[0] | Should -Be 'sync'
        $plan[0].Arguments | Should -Contain '--frozen'
        Get-KoumoriTestArgument $plan[0] '--extra' | Should -Be 'encoder'
        Test-Path (Join-Path $script:projectRoot '.cache') | Should -BeFalse
    }

    It 'plans Status without needing a version or private model artifacts' {
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Status)

        $plan.Count | Should -Be 1
        $plan[0].Arguments | Should -Contain 'koumori.workflow'
        $plan[0].Arguments | Should -Contain 'status'
        Get-KoumoriTestArgument $plan[0] '--root' | Should -Be $script:projectRoot
        Test-Path (Join-Path $script:projectRoot 'artifacts') | Should -BeFalse
    }

    It 'keeps Analyze useful before there are enough independent sources to split' {
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Analyze -Options $script:options)

        $plan.Count | Should -Be 1
        $plan[0].Arguments | Should -Contain 'koumori.workflow'
        $plan[0].Arguments | Should -Contain 'analyze'
        Get-KoumoriTestArgument $plan[0] '--root' | Should -Be $script:projectRoot
        $plan[0].Arguments | Should -Not -Contain 'prepare'
        $plan[0].Arguments | Should -Not -Contain '--skip-fingerprints'
        Get-KoumoriTestArgument $plan[0] '--output' | Should -Be (Join-Path $script:projectRoot 'artifacts/analyses/workflow-test')
    }

    It 'prepares the audited corpus before features with one version and absolute connected paths' {
        $outside = New-KoumoriTestProject
        Push-Location -LiteralPath $outside
        try
        {
            $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Prepare -Options $script:options)
        }
        finally
        {
            Pop-Location
        }

        $plan.Count | Should -Be 2
        $plan[0].Arguments[0] | Should -Be 'run'
        $plan[0].Arguments | Should -Contain 'data'
        $plan[0].Arguments | Should -Not -Contain '--skip-audio'
        $plan[0].Arguments | Should -Not -Contain '--skip-fingerprints'
        Get-KoumoriTestArgument $plan[0] '--config' | Should -Be (Join-Path $script:projectRoot 'configs/corpus.json')
        $corpus = Get-KoumoriTestArgument $plan[0] '--workspace'
        Get-KoumoriTestArgument $plan[1] '--root' | Should -Be $corpus
        Get-KoumoriTestArgument $plan[1] '--recordings' | Should -Be (Join-Path $corpus 'data/manifests/recordings.jsonl')
        Get-KoumoriTestArgument $plan[1] '--segments' | Should -Be (Join-Path $corpus 'data/manifests/segments.jsonl')
        Get-KoumoriTestArgument $plan[1] '--output' | Should -Be (Join-Path $script:projectRoot 'artifacts/prepared/workflow-test')
        Test-Path (Join-Path $script:projectRoot 'artifacts') | Should -BeFalse
    }

    It 'trains then exports a validation candidate without automatically reading test or publishing' {
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Train -Options $script:options)

        $plan.Count | Should -Be 3
        $plan[0].Arguments | Should -Contain 'overfit'
        Get-KoumoriTestArgument $plan[0] '--steps' | Should -Be '100'
        $plan[1].Arguments | Should -Contain 'train'
        $plan[2].Arguments | Should -Contain 'export-candidate'
        $prepared = Get-KoumoriTestArgument $plan[0] '--prepared'
        Get-KoumoriTestArgument $plan[1] '--prepared' | Should -Be $prepared
        Get-KoumoriTestArgument $plan[2] '--prepared' | Should -Be $prepared
        Get-KoumoriTestArgument $plan[1] '--version' | Should -Be 'workflow-test'
        Get-KoumoriTestArgument $plan[1] '--seeds' | Should -Be '17,29,43'
        Get-KoumoriTestArgument $plan[1] '--epochs' | Should -Be '4'
        Get-KoumoriTestArgument $plan[1] '--patience' | Should -Be '2'
        Get-KoumoriTestArgument $plan[1] '--batch-size' | Should -Be '3'
        Get-KoumoriTestArgument $plan[2] '--run' | Should -Be (Get-KoumoriTestArgument $plan[1] '--output')
        foreach ($step in $plan)
        {
            $step.Arguments | Should -Not -Contain 'pipeline'
            $step.Arguments | Should -Not -Contain 'finalize'
            $step.Arguments | Should -Not -Contain 'publish'
            $step.Arguments | Should -Not -Contain '--initial-package'
        }
    }

    It 'qualifies an encoder against the prepared data before extracting CPU contexts' {
        $script:options.Device = 'cuda'
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Context -Options $script:options)

        $plan.Count | Should -Be 2
        $plan[0].Arguments | Should -Contain 'koumori.workflow'
        $plan[0].Arguments | Should -Contain 'encoder'
        Get-KoumoriTestArgument $plan[0] '--root' | Should -Be $script:projectRoot
        Get-KoumoriTestArgument $plan[0] '--prepared' | Should -Be (Get-KoumoriTestArgument $plan[1] '--prepared')
        Get-KoumoriTestArgument $plan[0] '--download-cache' | Should -Be (Join-Path $script:projectRoot '.cache/whisper')
        $plan[1].Arguments | Should -Contain 'koumori.ml.context_features'
        Get-KoumoriTestArgument $plan[1] '--device' | Should -Be 'cpu'
        Get-KoumoriTestArgument $plan[0] '--output' | Should -Be (Join-Path (Get-KoumoriTestArgument $plan[1] '--output') 'encoder-package')
        $plan[1].Arguments | Should -Not -Contain '--maximum-recordings'
        $plan[1].Arguments | Should -Not -Contain '--maximum-cores'
    }

    It 'connects new contextual training to the BaseVersion data and schema1 parent rather than an old installed model' {
        $baseOptions = $script:options.Clone()
        $baseOptions.Version = $script:options.BaseVersion
        $acoustic = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Train -Options $baseOptions)
        $context = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Context -Options $baseOptions)
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task TrainContext -Options $script:options)

        $plan.Count | Should -Be 1
        $plan[0].Arguments | Should -Contain 'train-context'
        Get-KoumoriTestArgument $plan[0] '--prepared' | Should -Be (Get-KoumoriTestArgument $acoustic[1] '--prepared')
        Get-KoumoriTestArgument $plan[0] '--context-root' | Should -Be (Get-KoumoriTestArgument $context[1] '--output')
        Get-KoumoriTestArgument $plan[0] '--initial-package' | Should -Be (Join-Path (Get-KoumoriTestArgument $acoustic[1] '--output') 'package')
        Get-KoumoriTestArgument $plan[0] '--output' | Should -Be (Join-Path $script:projectRoot 'artifacts/runs/workflow-test')
        Get-KoumoriTestArgument $plan[0] '--version' | Should -Be 'workflow-test'
        $plan[0].Arguments | Should -Not -Contain '--initial-context-package'
        $plan[0].Arguments | Should -Not -Contain '--guard-actual-quality'
        $plan[0].Arguments | Should -Not -Contain (Join-Path $script:projectRoot 'artifacts/model')
        $script:options.Version | Should -Be 'workflow-test'
    }

    It 'rejects missing or identical BaseVersion before any training can run' -TestCases @(
        @{ BaseVersion = '' }, @{ BaseVersion = 'workflow-test' }, @{ BaseVersion = '../old' }
    ) {
        param($BaseVersion)
        $script:options.BaseVersion = $BaseVersion

        { Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task TrainContext -Options $script:options } | Should -Throw '*BaseVersion*'
    }

    It 'builds a complete new-data model chain without installing or reading frozen test data' {
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Build -Options $script:options)

        $plan.Count | Should -Be 9
        $expected = @('analyze', 'data', 'prepare', 'overfit', 'train', 'export-candidate', 'encoder', 'koumori.ml.context_features', 'train-context')
        for ($index = 0; $index -lt $expected.Count; $index++)
        {
            $plan[$index].Arguments | Should -Contain $expected[$index]
            $plan[$index].Arguments | Should -Not -Contain 'finalize'
            $plan[$index].Arguments | Should -Not -Contain 'pipeline'
            $plan[$index].Arguments | Should -Not -Contain 'install'
            $plan[$index].Arguments | Should -Not -Contain 'koumori.ml.acceptance'
        }
        Get-KoumoriTestArgument $plan[-1] '--prepared' | Should -Be (Get-KoumoriTestArgument $plan[4] '--prepared')
        Get-KoumoriTestArgument $plan[-1] '--context-root' | Should -Be (Get-KoumoriTestArgument $plan[7] '--output')
        Get-KoumoriTestArgument $plan[-1] '--initial-package' | Should -Be (Join-Path (Get-KoumoriTestArgument $plan[4] '--output') 'package')
        Get-KoumoriTestArgument $plan[-1] '--version' | Should -Be 'workflow-test-context'
    }

    It 'rejects an unsafe version path <Version>' -TestCases @(
        @{ Version = '../outside' }, @{ Version = 'bad/name' }, @{ Version = 'bad\name' },
        @{ Version = '' }, @{ Version = '  version' }, @{ Version = 'semi;colon' }
    ) {
        param($Version)
        $script:options.Version = $Version

        { Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Prepare -Options $script:options } | Should -Throw '*Version*'
        Test-Path (Join-Path $script:projectRoot 'artifacts') | Should -BeFalse
    }

    It 'passes sample paths and literal titles as individual arguments without shell interpolation' {
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task AddSample -Options $script:options)

        $plan.Count | Should -Be 1
        $plan[0].Arguments | Should -Contain 'koumori.data.register'
        Get-KoumoriTestArgument $plan[0] '--video' | Should -Be (Join-Path $script:projectRoot $script:options.Video)
        Get-KoumoriTestArgument $plan[0] '--ass' | Should -Be (Join-Path $script:projectRoot $script:options.Ass)
        Get-KoumoriTestArgument $plan[0] '--title' | Should -Be $script:options.Title
        $plan[0].Arguments | Should -Contain '--fully-checked'
        $plan[0].Arguments | Should -Not -Contain '--replace-ass'
    }

    It 'keeps audio track zero and passes selected pair and mapping snapshot explicitly' {
        $script:options.Remove('Video')
        $script:options.Media = 'imports/录音 1.flac'
        $script:options.AudioStreamIndex = 0
        $script:options.UseSelectedMedia = $true
        $script:options.MappingProfile = 'profiles/角色 $中文.json'
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task AddSample -Options $script:options)
        Get-KoumoriTestArgument $plan[0] '--video' | Should -Be (Join-Path $script:projectRoot $script:options.Media)
        Get-KoumoriTestArgument $plan[0] '--audio-stream-index' | Should -Be '0'
        Get-KoumoriTestArgument $plan[0] '--mapping-profile' | Should -Be (Join-Path $script:projectRoot $script:options.MappingProfile)
        $plan[0].Arguments | Should -Contain '--use-selected-media'
        $script:options.AudioStreamIndex = -1
        { Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task AddSample -Options $script:options } | Should -Throw '*AudioStreamIndex*'
    }

    It 'accepts -Media on the entry script and handles a literal JSON profile as one argument' {
        $profile = '{"schema_version":1,"name":"双语","rules":[]}'
        $output = & $script:powerShell -NoProfile -File $script:workflowPath AddSample -Media 'test.m4a' -Ass 'test.ass' -Title 'Title' -AudioStreamIndex 0 -FullyChecked -MappingProfile $profile -UseSelectedMedia -WhatIf
        $LASTEXITCODE | Should -Be 0
        $output -join ' ' | Should -Match '--audio-stream-index" "0"'
        $output -join ' ' | Should -Match '--mapping-profile'
        $output -join ' ' | Should -Match '--use-selected-media'
    }

    It 'requires exactly one explicit checked-coverage choice for AddSample' -TestCases @(
        @{ FullyChecked = $false; CheckedRanges = '' }, @{ FullyChecked = $true; CheckedRanges = 'ranges.json' }
    ) {
        param($FullyChecked, $CheckedRanges)
        $script:options.FullyChecked = $FullyChecked
        $script:options.CheckedRanges = $CheckedRanges

        { Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task AddSample -Options $script:options } | Should -Throw '*FullyChecked*'
    }

    It 'keeps partial coverage and explicit ASS replacement visible in the import command' {
        $script:options.FullyChecked = $false
        $script:options.CheckedRanges = 'imports/已校范围.json'
        $script:options.ReplaceAss = $true

        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task AddSample -Options $script:options)

        Get-KoumoriTestArgument $plan[0] '--checked-ranges' | Should -Be ('@' + (Join-Path $script:projectRoot $script:options.CheckedRanges))
        $plan[0].Arguments | Should -Contain '--replace-ass'
        $plan[0].Arguments | Should -Not -Contain '--fully-checked'
    }

    It 'requires an explicit owner-review reason before planning acceptance' {
        $script:options.Reason = ' '

        { Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Accept -Options $script:options } | Should -Throw '*Reason*'
    }

    It 'plans owner acceptance into a new package and preserves the separate immutable source' {
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Accept -Options $script:options)

        $plan[0].Arguments | Should -Contain 'koumori.ml.acceptance'
        Get-KoumoriTestArgument $plan[0] '--package' | Should -Be (Join-Path $script:projectRoot $script:options.Package)
        Get-KoumoriTestArgument $plan[0] '--output' | Should -Be (Join-Path $script:projectRoot 'artifacts/runs/workflow-test/package')
        Get-KoumoriTestArgument $plan[0] '--reason' | Should -Be $script:options.Reason
        Get-KoumoriTestArgument $plan[0] '--reviewer' | Should -Be 'project-owner'
        Get-KoumoriTestArgument $plan[0] '--artifacts' | Should -Be (Join-Path $script:projectRoot 'artifacts')
    }

    It 'uses the verified install helper and never invents acceptance for Install' {
        $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $script:projectRoot -Task Install -Options $script:options)

        $plan[0].Arguments | Should -Contain 'koumori.workflow'
        $plan[0].Arguments | Should -Contain 'install'
        $plan[0].Arguments | Should -Not -Contain 'koumori.ml.acceptance'
        $plan[0].Arguments | Should -Not -Contain '--reason'
    }
}

Describe 'Koumori workflow execution boundaries' {
    It 'preserves native failure exit codes with native error preference <NativeErrors>' -TestCases @(
        @{ NativeErrors = $false }, @{ NativeErrors = $true }
    ) {
        param($NativeErrors)
        $previousNativePreference = Get-Variable PSNativeCommandUseErrorActionPreference -Scope Global -ErrorAction Ignore
        $failure = $null
        try
        {
            $global:PSNativeCommandUseErrorActionPreference = $NativeErrors
            Invoke-KoumoriCommand -Executable $script:powerShell -Arguments @('-NoLogo', '-NoProfile', '-Command', 'exit 23')
        }
        catch
        {
            $failure = $_
        }
        finally
        {
            if ($null -eq $previousNativePreference)
            {
                Remove-Variable PSNativeCommandUseErrorActionPreference -Scope Global -ErrorAction Ignore
            }
            else
            {
                $global:PSNativeCommandUseErrorActionPreference = $previousNativePreference.Value
            }
        }

        $failure | Should -Not -BeNullOrEmpty
        $failure.Exception.Data['ExitCode'] | Should -Be 23
    }

    It 'restores the caller location and cache environment on success and failure' -TestCases @(
        @{ FailSecond = $false }, @{ FailSecond = $true }
    ) {
        param($FailSecond)
        $project = New-KoumoriTestProject
        InModuleScope Koumori.Workflow -Parameters @{ Project = $project; FailSecond = $FailSecond } {
            param($Project, $FailSecond)
            $originalLocation = (Get-Location).Path
            $names = @('UV_CACHE_DIR', 'UV_PYTHON_INSTALL_DIR', 'TMPDIR', 'TMP', 'TEMP', 'TORCH_HOME', 'XDG_CACHE_HOME',
                'PYTHONUTF8', 'PYTHONIOENCODING', 'PYTHONPATH')
            $previous = @{}
            foreach ($name in $names)
            {
                $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
                [Environment]::SetEnvironmentVariable($name, "caller-sentinel-$name", 'Process')
            }
            $calls = [Collections.Generic.List[object]]::new()
            Mock Get-Command { [pscustomobject]@{ Source = 'fake-uv' } } -ParameterFilter { $Name -eq 'uv' }
            Mock Invoke-KoumoriCommand {
                param($Executable, $Arguments)
                (Get-Location).Path | Should -Be $Project
                foreach ($name in @('UV_CACHE_DIR', 'UV_PYTHON_INSTALL_DIR', 'TMPDIR', 'TMP', 'TEMP', 'TORCH_HOME', 'XDG_CACHE_HOME'))
                {
                    [IO.Path]::GetRelativePath($Project, [Environment]::GetEnvironmentVariable($name, 'Process')).StartsWith('..') | Should -BeFalse
                }
                $env:PYTHONUTF8 | Should -Be '1'
                $env:PYTHONIOENCODING | Should -Be 'utf-8'
                $calls.Add(@($Arguments))
                if ($FailSecond -and $Arguments -contains 'second') { throw 'synthetic-native-failure' }
            }
            $plan = @('first', 'second', 'third') | ForEach-Object {
                [pscustomobject]@{ Kind = 'Command'; Description = $_; Arguments = @('run', $_) }
            }
            try
            {
                if ($FailSecond)
                {
                    { Invoke-KoumoriWorkflow -ProjectRoot $Project -Plan $plan } | Should -Throw '*synthetic-native-failure*'
                    $calls.Count | Should -Be 2
                }
                else
                {
                    Invoke-KoumoriWorkflow -ProjectRoot $Project -Plan $plan
                    $calls.Count | Should -Be 3
                }
                (Get-Location).Path | Should -Be $originalLocation
                foreach ($name in $names)
                {
                    [Environment]::GetEnvironmentVariable($name, 'Process') | Should -Be "caller-sentinel-$name"
                }
            }
            finally
            {
                Set-Location -LiteralPath $originalLocation
                foreach ($name in $names)
                {
                    [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
                }
            }
        }
    }

    It 'resolves auto once for actual training and never forwards auto to torch' {
        $project = New-KoumoriTestProject
        InModuleScope Koumori.Workflow -Parameters @{ Project = $project } {
            param($Project)
            Mock Get-Command { [pscustomobject]@{ Source = 'fake-uv' } } -ParameterFilter { $Name -eq 'uv' }
            Mock Invoke-KoumoriCommand {
                param($Executable, $Arguments)
                if ($Arguments -contains 'device') { return 'cpu' }
                $Arguments | Should -Not -Contain 'auto'
            }
            $plan = Get-KoumoriWorkflowPlan -ProjectRoot $Project -Task Train -Options @{ Version = 'auto-test'; Device = 'auto' }

            Invoke-KoumoriWorkflow -ProjectRoot $Project -Plan $plan

            Should -Invoke Invoke-KoumoriCommand -Times 1 -Exactly -ParameterFilter { $Arguments -contains 'device' }
            Should -Invoke Invoke-KoumoriCommand -Times 3 -Exactly -ParameterFilter { $Arguments -contains '--device' -and $Arguments -contains 'cpu' }
        }
    }

    It 'uses one executable when duplicate PATH entries resolve several copies of uv' {
        $project = New-KoumoriTestProject
        InModuleScope Koumori.Workflow -Parameters @{ Project = $project } {
            param($Project)
            Mock Get-Command { @([pscustomobject]@{ Source = 'first-uv' }, [pscustomobject]@{ Source = 'second-uv' }) } -ParameterFilter { $Name -eq 'uv' }
            Mock Invoke-KoumoriCommand {
                param($Executable, $Arguments)
                $Executable | Should -Be 'first-uv'
            }
            $plan = Get-KoumoriWorkflowPlan -ProjectRoot $Project -Task Status

            Invoke-KoumoriWorkflow -ProjectRoot $Project -Plan $plan

            Should -Invoke Invoke-KoumoriCommand -Times 1 -Exactly
        }
    }

    It 'does not probe a training device because a literal sample title happens to be auto' {
        $project = New-KoumoriTestProject
        InModuleScope Koumori.Workflow -Parameters @{ Project = $project } {
            param($Project)
            Mock Get-Command { [pscustomobject]@{ Source = 'fake-uv' } } -ParameterFilter { $Name -eq 'uv' }
            Mock Invoke-KoumoriCommand {
                param($Executable, $Arguments)
                if ($Arguments -contains 'device') { throw 'unexpected-training-device-probe' }
            }
            $plan = Get-KoumoriWorkflowPlan -ProjectRoot $Project -Task AddSample -Options @{
                Video = 'sample.mp4'; Ass = 'sample.ass'; Title = 'auto'; FullyChecked = $true
            }

            Invoke-KoumoriWorkflow -ProjectRoot $Project -Plan $plan

            Should -Invoke Invoke-KoumoriCommand -Times 1 -Exactly
        }
    }
}

Describe 'Koumori PowerShell frontends' {
    It 'prints the <Task> WhatIf plan without uv, Python, network or new directories' -TestCases @(
        @{ Task = 'Setup' }, @{ Task = 'Status' }, @{ Task = 'AddSample' }, @{ Task = 'Analyze' },
        @{ Task = 'Prepare' }, @{ Task = 'Train' }, @{ Task = 'Context' }, @{ Task = 'TrainContext' }, @{ Task = 'Build' },
        @{ Task = 'Accept' }, @{ Task = 'Install' }
    ) {
        param($Task)
        $project = New-KoumoriTestProject
        $scripts = Copy-KoumoriTestScripts $project
        $before = @(Get-ChildItem -LiteralPath $project -Recurse -Force | ForEach-Object FullName)
        $parameters = @('-NoLogo', '-NoProfile', '-File', (Join-Path $scripts 'koumori.ps1'), $Task, '-WhatIf',
            '-Version', 'whatif-test', '-BaseVersion', 'base-test', '-Video', 'imports/test.mp4', '-Ass', 'imports/test.ass',
            '-Title', '字幕', '-FullyChecked', '-Package', 'artifacts/runs/source/package', '-Reason', '项目负责人已复核使用结果')
        $previousPath = $env:PATH
        try
        {
            $env:PATH = ''
            $console = & $script:powerShell @parameters 2>&1 | Out-String
            $exitCode = $LASTEXITCODE
        }
        finally
        {
            $env:PATH = $previousPath
        }

        $exitCode | Should -Be 0 -Because $console
        $console | Should -Match 'uv '
        @(Get-ChildItem -LiteralPath $project -Recurse -Force | ForEach-Object FullName) | Should -Be $before
    }

    It 'propagates uv exit status from run.ps1 to its caller without running Python' {
        $project = New-KoumoriTestProject
        $scripts = Copy-KoumoriTestScripts $project
        $tools = Join-Path $project 'fake-tools'
        New-KoumoriFailingUv $tools 29
        $previousPath = $env:PATH
        try
        {
            $env:PATH = $tools + [IO.Path]::PathSeparator + $previousPath
            $console = & $script:powerShell -NoLogo -NoProfile -File (Join-Path $scripts 'run.ps1') python -m does_not_execute 2>&1 | Out-String
            $exitCode = $LASTEXITCODE
        }
        finally
        {
            $env:PATH = $previousPath
        }

        $exitCode | Should -Be 29 -Because $console
    }
}
