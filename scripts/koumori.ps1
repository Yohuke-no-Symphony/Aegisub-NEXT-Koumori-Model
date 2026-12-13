#requires -Version 7.2
<#
.SYNOPSIS
添加样本、分析数据、准备特征、训练及安装 AegiNext Koumori 模型。
.EXAMPLE
pwsh ./scripts/koumori.ps1 Prepare -Version 2026.10.26.1
.EXAMPLE
pwsh ./scripts/koumori.ps1 Train -Version 2026.10.26.1 -WhatIf
#>
[CmdletBinding(SupportsShouldProcess, ConfirmImpact = 'Low')]
param(
    [Parameter(Position = 0)]
    [ValidateSet('Setup', 'Status', 'AddSample', 'ExportSegments', 'Analyze', 'Prepare', 'Train', 'Context', 'TrainContext', 'CheckBaseline', 'Refine', 'Build', 'Accept', 'Install')]
    [string]$Task = 'Status',
    [string]$Version,
    [string]$Config = 'configs/corpus.json',
    [ValidateSet('auto', 'cpu', 'mps', 'cuda')][string]$Device = 'auto',
    [ValidatePattern('^[0-9]+(,[0-9]+)*$')][string]$Seeds = '17,29,43',
    [ValidateRange(1, 10000)][int]$Epochs = 80,
    [ValidateRange(1, 10000)][int]$Patience = 10,
    [ValidateRange(1, 1024)][int]$BatchSize = 8,
    [ValidateRange(1, 10000)][int]$ContextEpochs = 12,
    [ValidateRange(1, 10000)][int]$ContextPatience = 8,
    [string]$BaseVersion,
    [string]$EncoderPackage,
    [Alias('Media')][string]$Video,
    [ValidateRange(0, [int]::MaxValue)][Nullable[int]]$AudioStreamIndex,
    [switch]$UseSelectedMedia,
    [string]$MappingProfile,
    [string]$SourceMedia,
    [string]$Ass,
    [string]$Title,
    [ValidateSet('unknown', 'speech', 'singing', 'mixed')][string]$Domain = 'unknown',
    [switch]$FullyChecked,
    [string]$CheckedRanges,
    [switch]$ReplaceAss,
    [string]$Package,
    [string]$Reviewer = 'project-owner',
    [string]$Reason
)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'Koumori.Workflow.psm1') -Force
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$options = @{}
foreach ($entry in $PSBoundParameters.GetEnumerator()) { $options[$entry.Key] = $entry.Value }
try
{
    $plan = @(Get-KoumoriWorkflowPlan -ProjectRoot $projectRoot -Task $Task -Options $options)
    foreach ($step in $plan)
    {
        Write-Host $step.Description
        Write-Host ('uv ' + (($step.Arguments | ForEach-Object { ConvertTo-Json -InputObject $_ -Compress }) -join ' '))
    }
    if ($PSCmdlet.ShouldProcess($projectRoot, "执行 $Task"))
    {
        Invoke-KoumoriWorkflow -ProjectRoot $projectRoot -Plan $plan
    }
}
catch
{
    Write-Error -Message $_.Exception.Message -ErrorAction Continue
    if ($_.Exception.Data.Contains('ExitCode')) { exit [int]$_.Exception.Data['ExitCode'] }
    exit 1
}
