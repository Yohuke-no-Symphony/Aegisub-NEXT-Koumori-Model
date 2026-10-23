#requires -Version 7.2
[CmdletBinding(PositionalBinding = $false)]
param([Parameter(Position = 0, ValueFromRemainingArguments = $true)][string[]]$CommandArguments)
$ErrorActionPreference = 'Stop'
Import-Module (Join-Path $PSScriptRoot 'Koumori.Workflow.psm1') -Force
try
{
    if (!$CommandArguments.Count) { throw '用法：pwsh ./scripts/run.ps1 <命令及参数>，例如 koumori ml --help。' }
    $plan = @([pscustomobject]@{ Kind = 'Command'; Description = '运行本项目工具'; Arguments = @('run') + $CommandArguments })
    Invoke-KoumoriWorkflow -ProjectRoot ([IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))) -Plan $plan
}
catch
{
    Write-Error -Message $_.Exception.Message -ErrorAction Continue
    if ($_.Exception.Data.Contains('ExitCode')) { exit [int]$_.Exception.Data['ExitCode'] }
    exit 1
}
