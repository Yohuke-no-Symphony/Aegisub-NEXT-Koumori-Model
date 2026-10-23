#requires -Version 7.2
<#
.SYNOPSIS
启动、构建或发布 Koumori Terminal.Gui 样本导入工具。
.EXAMPLE
pwsh ./scripts/sample-import.ps1
.EXAMPLE
pwsh ./scripts/sample-import.ps1 Publish -RuntimeIdentifier osx-arm64
.EXAMPLE
pwsh ./scripts/sample-import.ps1 -Video 'data/incoming/片段.mp4' -Ass 'data/incoming/片段.ass'
#>
[CmdletBinding(SupportsShouldProcess, ConfirmImpact = 'Low')]
param(
    [Parameter(Position = 0)][ValidateSet('Run', 'Build', 'Publish')][string]$Task = 'Run',
    [ValidateSet('Debug', 'Release')][string]$Configuration = 'Release',
    [ValidateSet('win-x64', 'osx-arm64')][string]$RuntimeIdentifier,
    [string]$Video,
    [string]$Ass,
    [string]$Title,
    [ValidateSet('unknown', 'speech', 'singing', 'mixed')][string]$Domain,
    [switch]$FullyChecked,
    [string]$CheckedRanges,
    [switch]$ReplaceAss,
    [switch]$ToolHelp
)
$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$projectFile = Join-Path $projectRoot 'tools/Koumori.SampleImport/Koumori.SampleImport.csproj'
if ($Task -eq 'Publish' -and !$RuntimeIdentifier)
{
    if ($IsWindows) { $RuntimeIdentifier = 'win-x64' }
    elseif ($IsMacOS) { $RuntimeIdentifier = 'osx-arm64' }
    else { throw '请显式选择 -RuntimeIdentifier win-x64 或 osx-arm64。' }
}
if ($FullyChecked -and $CheckedRanges) { throw '-FullyChecked 和 -CheckedRanges 不能同时指定。' }
if (!$PSCmdlet.ShouldProcess($projectRoot, "$Task Terminal.Gui 样本导入工具 $RuntimeIdentifier")) { return }
$previousLocation = Get-Location
$temporaryPath = Join-Path $projectRoot '.cache/tmp'
$environmentNames = @('TMPDIR', 'TMP', 'TEMP')
$previousEnvironment = @{}
foreach ($name in $environmentNames) { $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
$ownedStage = $null
try
{
    Set-Location -LiteralPath $projectRoot
    [IO.Directory]::CreateDirectory($temporaryPath) | Out-Null
    foreach ($name in $environmentNames) { [Environment]::SetEnvironmentVariable($name, $temporaryPath, 'Process') }
    $dotnet = Get-Command dotnet -CommandType Application -ErrorAction Stop | Select-Object -First 1
    function Invoke-SampleImportDotnet([string[]]$Arguments)
    {
        $PSNativeCommandUseErrorActionPreference = $false
        $global:LASTEXITCODE = 0
        & $dotnet.Source @Arguments
        if ($LASTEXITCODE -ne 0)
        {
            $failure = [InvalidOperationException]::new("dotnet 执行失败，退出码 $LASTEXITCODE。")
            $failure.Data['ExitCode'] = $LASTEXITCODE
            throw $failure
        }
    }
    switch ($Task)
    {
        'Run'
        {
            $arguments = [Collections.Generic.List[string]]::new()
            $arguments.AddRange([string[]]@('run', '--project', $projectFile, '--configuration', $Configuration,
                '--no-launch-profile', '--', '--project', $projectRoot))
            foreach ($name in @('Video', 'Ass', 'Title', 'Domain', 'CheckedRanges'))
            {
                $value = Get-Variable -Name $name -ValueOnly
                if (!$value) { continue }
                $option = if ($name -eq 'CheckedRanges') { '--checked-ranges' } else { '--' + $name.ToLowerInvariant() }
                if ($name -in @('Video', 'Ass', 'CheckedRanges')) { $value = [IO.Path]::GetFullPath($value, $projectRoot) }
                $arguments.Add($option)
                $arguments.Add($value)
            }
            if ($FullyChecked) { $arguments.Add('--fully-checked') }
            if ($ReplaceAss) { $arguments.Add('--replace-ass') }
            if ($ToolHelp) { $arguments.Add('--help') }
            Invoke-SampleImportDotnet $arguments.ToArray()
        }
        'Build'
        {
            Invoke-SampleImportDotnet @('build', $projectFile, '--configuration', $Configuration, '--nologo')
        }
        'Publish'
        {
            $parent = Join-Path $projectRoot "artifacts/tools/sample-import/$RuntimeIdentifier"
            [IO.Directory]::CreateDirectory($parent) | Out-Null
            $buildId = 'build-' + [Guid]::NewGuid().ToString('N').Substring(0, 12)
            $destination = Join-Path $parent $buildId
            $ownedStage = Join-Path $parent ('.' + $buildId + '.staging')
            [IO.Directory]::CreateDirectory($ownedStage) | Out-Null
            $payload = $ownedStage
            $entry = if ($RuntimeIdentifier -eq 'osx-arm64') { 'koumori-sample-import' } else { 'koumori-sample-import.exe' }
            Invoke-SampleImportDotnet @('publish', $projectFile, '--configuration', $Configuration,
                '--runtime', $RuntimeIdentifier, '--self-contained', 'false', '-p:PublishTrimmed=false',
                '-p:PublishSingleFile=false', '--output', $payload, '--nologo')
            $hostName = if ($RuntimeIdentifier -eq 'osx-arm64') { 'koumori-sample-import' } else { 'koumori-sample-import.exe' }
            foreach ($name in @($hostName, 'koumori-sample-import.dll', 'koumori-sample-import.deps.json', 'koumori-sample-import.runtimeconfig.json'))
            {
                if (!(Test-Path -LiteralPath (Join-Path $payload $name) -PathType Leaf)) { throw "发布产物缺失：$name" }
            }
            $manifest = [ordered]@{
                schemaVersion = 1
                tool = 'Koumori.SampleImport'
                runtimeIdentifier = $RuntimeIdentifier
                configuration = $Configuration
                entry = $entry
                selfContained = $false
                requiredRuntime = 'Microsoft.NETCore.App 10.0'
                projectRootDiscovery = 'ancestor-or-project-argument'
            }
            $manifest | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $ownedStage 'sample-import-package.json') -Encoding utf8
            Move-Item -LiteralPath $ownedStage -Destination $destination
            $ownedStage = $null
            Write-Host ('终端工具：' + (Join-Path $destination $entry))
            Write-Host '在终端运行；目标机器需安装 .NET 10 Runtime、PowerShell 7 和项目导入依赖。'
        }
    }
}
catch
{
    Write-Error -Message $_.Exception.Message -ErrorAction Continue
    if ($_.Exception.Data.Contains('ExitCode')) { exit [int]$_.Exception.Data['ExitCode'] }
    exit 1
}
finally
{
    if ($ownedStage -and (Test-Path -LiteralPath $ownedStage)) { Remove-Item -LiteralPath $ownedStage -Recurse -Force }
    foreach ($name in $previousEnvironment.Keys) { [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name], 'Process') }
    Set-Location -LiteralPath $previousLocation.Path
}
