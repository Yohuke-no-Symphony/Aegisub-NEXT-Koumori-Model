#requires -Version 7.2

BeforeAll {
    $script:pwsh = (Get-Command pwsh -CommandType Application | Select-Object -First 1).Source
    $script:root = Join-Path $TestDrive '模型 项目'
    $script:launcher = Join-Path $root 'tools.ps1'
    $script:legacy = Join-Path $root 'scripts/sample-import.ps1'
    [IO.Directory]::CreateDirectory((Split-Path $legacy)) | Out-Null
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../../tools.ps1') -Destination $launcher
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../../scripts/sample-import.ps1') -Destination $legacy
    foreach ($target in 'Cli', 'Desktop')
    {
        $project = Join-Path $root "tools/AegiNext.Koumori.Tools.$target"
        [IO.Directory]::CreateDirectory($project) | Out-Null
        [IO.File]::WriteAllText((Join-Path $project "AegiNext.Koumori.Tools.$target.csproj"), '<Project />')
    }
    if ($IsWindows)
    {
        [IO.File]::WriteAllText((Join-Path $root 'dotnet.cmd'), "@echo off`r`necho %*`r`nexit /b %KOUMORI_EXIT_CODE%`r`n")
    }
    else
    {
        $path = Join-Path $root 'dotnet'
        [IO.File]::WriteAllText($path, "#!/bin/sh`nprintf '%s ' `"`$@`"`nprintf '\n'`nexit `"`$KOUMORI_EXIT_CODE`"`n")
        [IO.File]::SetUnixFileMode($path, [IO.UnixFileMode]::UserRead -bor [IO.UnixFileMode]::UserExecute)
    }
    function Invoke-KoumoriLauncherTest([string]$ScriptFile, [string[]]$Arguments, [int]$ExitCode = 0)
    {
        $PSNativeCommandUseErrorActionPreference = $false
        $oldPath = $env:PATH
        $oldCode = $env:KOUMORI_EXIT_CODE
        try
        {
            $env:PATH = $script:root + [IO.Path]::PathSeparator + $oldPath
            $env:KOUMORI_EXIT_CODE = "$ExitCode"
            $console = & $script:pwsh -NoLogo -NoProfile -File $ScriptFile @Arguments 2>&1 | Out-String
            return [pscustomobject]@{ Code = $LASTEXITCODE; Text = $console }
        }
        finally
        {
            $env:PATH = $oldPath
            $env:KOUMORI_EXIT_CODE = $oldCode
        }
    }
}

Describe 'Koumori tool entrypoints' {
    It 'launches Desktop by default with an absolute training project' {
        $run = Invoke-KoumoriLauncherTest $launcher @()
        $run.Code | Should -Be 0 -Because $run.Text
        $run.Text | Should -Match 'run --project .*AegiNext.Koumori.Tools.Desktop.csproj'
        $run.Text | Should -Match ('-- --project "?' + [regex]::Escape($root))
    }

    It 'forwards arguments literally to Cli under the tool separator' {
        $run = Invoke-KoumoriLauncherTest $launcher @('-Target', 'Cli', '-ToolArgs', 'train', '--version', 'run-27', '--seeds', '17,29')
        $run.Code | Should -Be 0 -Because $run.Text
        $run.Text | Should -Match 'AegiNext.Koumori.Tools.Cli.csproj'
        $run.Text | Should -Match 'train --version run-27 --seeds 17,29'
    }

    It 'builds both tools without starting either application' {
        $run = Invoke-KoumoriLauncherTest $launcher @('Build', '-Target', 'All')
        $run.Code | Should -Be 0 -Because $run.Text
        $run.Text | Should -Match 'build .*AegiNext.Koumori.Tools.Cli.csproj'
        $run.Text | Should -Match 'build .*AegiNext.Koumori.Tools.Desktop.csproj'
        $run.Text | Should -Not -Match '--project'
    }

    It 'rejects ambiguous run or build options' {
        (Invoke-KoumoriLauncherTest $launcher @('Run', '-Target', 'All')).Code | Should -Not -Be 0
        (Invoke-KoumoriLauncherTest $launcher @('Build', '-ToolArgs', 'jobs')).Code | Should -Not -Be 0
        (Invoke-KoumoriLauncherTest $launcher @('Run', '-ToolArgs', '--project', 'other')).Code | Should -Not -Be 0
    }

    It 'retains the sample import form and forwards the old options' {
        $run = Invoke-KoumoriLauncherTest $legacy @('-Video', 'song.mp4', '-AudioStreamIndex', '0',
            '-MappingProfile', 'mapping file.json', '-FullyChecked', '-UseSelectedMedia')
        $run.Code | Should -Be 0 -Because $run.Text
        $run.Text | Should -Match 'AegiNext.Koumori.Tools.Cli.csproj'
        $run.Text | Should -Match 'import-form .*--video .*song.mp4.*--fully-checked'
        $run.Text | Should -Match '--audio-stream-index 0 --mapping-profile .*mapping file.json'
        $run.Text | Should -Match '--use-selected-media'
    }

    It 'keeps WhatIf free of native invocations' {
        $run = Invoke-KoumoriLauncherTest $launcher @('Build', '-Target', 'All', '-WhatIf') 42
        $run.Code | Should -Be 0 -Because $run.Text
        $run.Text | Should -Not -Match '\.csproj'
    }

    It 'preserves tool exit codes' {
        (Invoke-KoumoriLauncherTest $launcher @('Run', '-Target', 'Cli', '-ToolArgs', 'jobs') 42).Code | Should -Be 42
    }
}
