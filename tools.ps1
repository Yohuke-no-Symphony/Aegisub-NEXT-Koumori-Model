#requires -Version 7.2
<#
.SYNOPSIS
运行或构建 AegiNext Koumori 管理工具。
.EXAMPLE
pwsh ./tools.ps1
.EXAMPLE
pwsh ./tools.ps1 Run -Target Cli -ToolArgs jobs
.EXAMPLE
./tools.ps1 -Target Cli -ToolArgs @('train', '--version', 'run-27', '--device', 'cpu')
.EXAMPLE
pwsh ./tools.ps1 Build -Target All
#>
[CmdletBinding(SupportsShouldProcess, ConfirmImpact = 'Low', PositionalBinding = $false)]
param(
    [ValidateSet('Run', 'Build')][string]$Task = 'Run',
    [ValidateSet('Desktop', 'Cli', 'All')][string]$Target = 'Desktop',
    [ValidateSet('Debug', 'Release')][string]$Configuration = 'Release',
    [string[]]$ToolArgs = @(),
    [Parameter(Position = 0, ValueFromRemainingArguments)][string[]]$Remaining = @()
)
$ErrorActionPreference = 'Stop'
if ($Remaining.Count -gt 0 -and $Remaining[0] -in 'Run', 'Build')
{
    if ($PSBoundParameters.ContainsKey('Task')) { throw '同一命令只能指定一次 Run 或 Build。' }
    $Task = $Remaining[0]
    $Remaining = @($Remaining | Select-Object -Skip 1)
}
if ($Remaining.Count -gt 0 -and !$PSBoundParameters.ContainsKey('ToolArgs'))
{
    throw '请指定 Run 或 Build，应用参数请放在 -ToolArgs 后。'
}
$ToolArgs += $Remaining
if ($Task -eq 'Run' -and $Target -eq 'All') { throw 'Run 需要选择 Desktop 或 Cli。' }
if ($Task -eq 'Build' -and $ToolArgs.Count) { throw '构建时不能传递应用参数。' }
if ($ToolArgs -contains '--project') { throw '项目根目录由 tools.ps1 自动传入。' }
$projectRoot = [IO.Path]::GetFullPath($PSScriptRoot)
$targets = switch ($Target)
{
    'Desktop' { 'Desktop' }
    'Cli' { 'Cli' }
    'All' { 'Desktop'; 'Cli' }
}
if (!$PSCmdlet.ShouldProcess($projectRoot, "$Task Koumori $Target")) { return }
$dotnet = (Get-Command dotnet -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$PSNativeCommandUseErrorActionPreference = $false
Push-Location -LiteralPath $projectRoot
try
{
    foreach ($name in $targets)
    {
        $projectFile = Join-Path $projectRoot "tools/AegiNext.Koumori.Tools.$name/AegiNext.Koumori.Tools.$name.csproj"
        if ($Task -eq 'Run')
        {
            $arguments = @('run', '--project', $projectFile, '--configuration', $Configuration,
                '--no-launch-profile', '--', '--project', $projectRoot) + $ToolArgs
        }
        else
        {
            $arguments = @('build', $projectFile, '--configuration', $Configuration, '--nologo')
        }
        & $dotnet @arguments
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
finally
{
    Pop-Location
}
