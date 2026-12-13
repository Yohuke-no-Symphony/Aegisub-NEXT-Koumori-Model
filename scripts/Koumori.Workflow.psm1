Set-StrictMode -Version Latest

function Get-KoumoriOption
{
    param([hashtable]$Options, [string]$Name, $Default)
    if ($Options.ContainsKey($Name) -and $null -ne $Options[$Name] -and "$($Options[$Name])" -ne '')
    {
        return $Options[$Name]
    }
    return $Default
}

function Resolve-KoumoriPath
{
    param([string]$ProjectRoot, [string]$Path)
    if ([IO.Path]::IsPathRooted($Path))
    {
        return [IO.Path]::GetFullPath($Path)
    }
    return [IO.Path]::GetFullPath([IO.Path]::Combine($ProjectRoot, $Path))
}

function Get-KoumoriWorkflowPlan
{
    param([Parameter(Mandatory)][string]$ProjectRoot, [Parameter(Mandatory)][string]$Task, [hashtable]$Options = @{})
    $projectPath = [IO.Path]::GetFullPath($ProjectRoot)
    $version = [string](Get-KoumoriOption $Options 'Version' '')
    $versionTasks = @('ExportSegments', 'Analyze', 'Prepare', 'Train', 'Context', 'TrainContext', 'CheckBaseline', 'Refine', 'Build', 'Accept')
    if ($Task -in $versionTasks -and $version -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
    {
        throw '请提供新的 -Version，使用 1–64 位字母、数字、点、下划线或短横线。'
    }
    $config = Resolve-KoumoriPath $projectPath (Get-KoumoriOption $Options 'Config' 'configs/corpus.json')
    $corpus = Join-Path $projectPath "artifacts/corpora/$version"
    $prepared = Join-Path $projectPath "artifacts/prepared/$version"
    $run = Join-Path $projectPath "artifacts/runs/$version"
    $contextRoot = Join-Path $projectPath "artifacts/context/$version"
    $device = [string](Get-KoumoriOption $Options 'Device' 'auto')
    if ($device -notin @('auto', 'cpu', 'mps', 'cuda'))
    {
        throw 'Device 必须为 auto、cpu、mps 或 cuda。'
    }
    $steps = [Collections.Generic.List[object]]::new()
    function Add-Command([string]$Description, [string[]]$Arguments)
    {
        $steps.Add([pscustomobject]@{ Kind = 'Command'; Description = $Description; Arguments = $Arguments })
    }
    switch ($Task)
    {
        'Setup'
        {
            Add-Command '安装锁定的 Python、训练及编码器依赖' @('sync', '--extra', 'encoder', '--frozen')
        }
        'Status'
        {
            Add-Command '查看样本、模型和本项目工具状态' @('run', 'python', '-m', 'koumori.workflow', 'status', '--root', $projectPath, '--config', $config)
        }
        'AddSample'
        {
            if ($Options.ContainsKey('Media'))
            {
                if ($Options.ContainsKey('Video')) { throw '请只指定一个 -Video 或 -Media。' }
                $Options = $Options.Clone()
                $Options.Video = $Options.Media
            }
            foreach ($name in @('Video', 'Ass', 'Title'))
            {
                if (!(Get-KoumoriOption $Options $name ''))
                {
                    throw "AddSample 需要 -$name。"
                }
            }
            $fullyChecked = [bool](Get-KoumoriOption $Options 'FullyChecked' $false)
            $ranges = [string](Get-KoumoriOption $Options 'CheckedRanges' '')
            if ($fullyChecked -eq [bool]$ranges)
            {
                throw 'AddSample 需要明确选择 -FullyChecked 或 -CheckedRanges <JSON>，两者不能同时使用。'
            }
            $arguments = @('run', 'python', '-m', 'koumori.data.register', '--config', $config,
                '--video', (Resolve-KoumoriPath $projectPath $Options.Video),
                '--ass', (Resolve-KoumoriPath $projectPath $Options.Ass), '--title', [string]$Options.Title,
                '--domain', [string](Get-KoumoriOption $Options 'Domain' 'unknown'))
            if ($fullyChecked) { $arguments += '--fully-checked' }
            else { $arguments += @('--checked-ranges', ('@' + (Resolve-KoumoriPath $projectPath $ranges))) }
            $stream = Get-KoumoriOption $Options 'AudioStreamIndex' $null
            if ($null -ne $stream)
            {
                if ("$stream" -notmatch '^\d+$') { throw 'AudioStreamIndex 必须是非负整数。' }
                $arguments += @('--audio-stream-index', [string]$stream)
            }
            $profile = [string](Get-KoumoriOption $Options 'MappingProfile' '')
            if ($profile)
            {
                if (!$profile.TrimStart().StartsWith('{'))
                {
                    $profile = Resolve-KoumoriPath $projectPath ($profile -replace '^@', '')
                }
                $arguments += @('--mapping-profile', $profile)
            }
            if ([bool](Get-KoumoriOption $Options 'UseSelectedMedia' $false)) { $arguments += '--use-selected-media' }
            if ([bool](Get-KoumoriOption $Options 'ReplaceAss' $false)) { $arguments += '--replace-ass' }
            Add-Command '复制并登记媒体与已校 ASS，保留配对、音轨和映射信息' $arguments
        }
        'ExportSegments'
        {
            $arguments = @('run', 'python', '-m', 'koumori.data.export_segments', '--config', $config,
                '--output', (Join-Path $projectPath "artifacts/segments/$version"))
            $source = [string](Get-KoumoriOption $Options 'SourceMedia' '')
            if ($source) { $arguments += @('--media', $source) }
            Add-Command '按标签导出可试听的 WAV 与 ASS 分段' $arguments
        }
        'Analyze'
        {
            Add-Command '核对配对、媒体、ASS 与覆盖，输出数据统计' @('run', 'python', '-m', 'koumori.workflow', 'analyze',
                '--root', $projectPath, '--config', $config, '--output', (Join-Path $projectPath "artifacts/analyses/$version"))
        }
        'Prepare'
        {
            Add-Command '提取音轨、审计同源指纹并划分数据集' @('run', 'koumori', 'data', '--config', $config, '--workspace', $corpus)
            Add-Command '计算语谱和波形特征，以及训练集归一化参数' @('run', 'koumori', 'ml', 'prepare', '--root', $corpus,
                '--recordings', (Join-Path $corpus 'data/manifests/recordings.jsonl'),
                '--segments', (Join-Path $corpus 'data/manifests/segments.jsonl'), '--output', $prepared)
        }
        'Train'
        {
            Add-Command '先用真实训练窗口执行 100 步容量检查' @('run', 'koumori', 'ml', 'overfit',
                '--prepared', $prepared, '--output', (Join-Path $run 'overfit'), '--steps', '100', '--device', $device)
            Add-Command '训练多个种子并按 validation 选择模型' @('run', 'koumori', 'ml', 'train', '--prepared', $prepared,
                '--output', $run, '--version', $version, '--device', $device,
                '--seeds', [string](Get-KoumoriOption $Options 'Seeds' '17,29,43'),
                '--epochs', [string](Get-KoumoriOption $Options 'Epochs' 80),
                '--patience', [string](Get-KoumoriOption $Options 'Patience' 10),
                '--batch-size', [string](Get-KoumoriOption $Options 'BatchSize' 8))
            Add-Command '导出选中的 ONNX 候选供复核' @('run', 'koumori', 'ml', 'export-candidate',
                '--prepared', $prepared, '--run', $run, '--device', $device)
        }
        'Context'
        {
            $encoderSource = Resolve-KoumoriPath $projectPath (Get-KoumoriOption $Options 'EncoderPackage' 'artifacts/context/whisper-small-v1/encoder-package')
            Add-Command '复用已验证编码器；首次使用时导出并验证 Whisper-small' @('run', '--extra', 'encoder', 'python', '-m',
                'koumori.workflow', 'encoder', '--prepared', $prepared, '--output', (Join-Path $contextRoot 'encoder-package'),
                '--root', $projectPath, '--source', $encoderSource, '--download-cache', (Join-Path $projectPath '.cache/whisper'))
            Add-Command '为 train/validation 提取 CPU FP32 上下文' @('run', '--extra', 'encoder', 'python', '-m',
                'koumori.ml.context_features', '--prepared', $prepared, '--output', $contextRoot,
                '--device', 'cpu', '--workers', '3', '--threads', '4', '--batch-size', '8')
        }
        'TrainContext'
        {
            $baseVersion = [string](Get-KoumoriOption $Options 'BaseVersion' '')
            if ($baseVersion -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$' -or $baseVersion -eq $version)
            {
                throw 'TrainContext 需要 -BaseVersion <已完成 Train/Context 的版本>，且必须与新 -Version 不同。'
            }
            Add-Command '使用同一语料的新声学父包训练上下文分支' @('run', '--extra', 'encoder', 'koumori', 'ml', 'train-context',
                '--prepared', (Join-Path $projectPath "artifacts/prepared/$baseVersion"),
                '--context-root', (Join-Path $projectPath "artifacts/context/$baseVersion"),
                '--initial-package', (Join-Path $projectPath "artifacts/runs/$baseVersion/package"),
                '--output', $run, '--version', $version, '--device', $device,
                '--epochs', [string](Get-KoumoriOption $Options 'ContextEpochs' 12),
                '--patience', [string](Get-KoumoriOption $Options 'ContextPatience' 8),
                '--batch-size', [string](Get-KoumoriOption $Options 'BatchSize' 8), '--calibrate-snap')
        }
        'CheckBaseline'
        {
            Add-Command '校验已验收的基准包、训练来源与隔离清单' @('run', 'python', '-B', '-m',
                'koumori.ml.generation_workflow', '--root', $projectPath, '--version', $version)
        }
        'Refine'
        {
            if ("$version-generation".Length -gt 64)
            {
                throw '增量训练的版本需要为 -generation 后缀预留空间。'
            }
            Add-Command '按已锁定的基准校验并增量训练打轴模型' @('run', 'python', '-B', '-m',
                'koumori.ml.generation_workflow', '--root', $projectPath, '--version', $version, '--train',
                '--device', $device, '--epochs', [string](Get-KoumoriOption $Options 'ContextEpochs' 12))
        }
        'Build'
        {
            foreach ($stage in @('Analyze', 'Prepare', 'Train', 'Context'))
            {
                foreach ($step in @(Get-KoumoriWorkflowPlan -ProjectRoot $projectPath -Task $stage -Options $Options))
                {
                    $steps.Add($step)
                }
            }
            $contextOptions = $Options.Clone()
            $contextOptions.BaseVersion = $version
            $contextOptions.Version = "$version-context"
            foreach ($step in @(Get-KoumoriWorkflowPlan -ProjectRoot $projectPath -Task 'TrainContext' -Options $contextOptions))
            {
                $steps.Add($step)
            }
        }
        'Accept'
        {
            $package = [string](Get-KoumoriOption $Options 'Package' '')
            $reason = [string](Get-KoumoriOption $Options 'Reason' '')
            if (!$package -or [string]::IsNullOrWhiteSpace($reason))
            {
                throw 'Accept 需要 -Package <候选目录> 和 -Reason <复核结论>。'
            }
            Add-Command '记录人工可用性验收，归档并安装新版本' @('run', 'python', '-m', 'koumori.ml.acceptance',
                '--package', (Resolve-KoumoriPath $projectPath $package), '--output', (Join-Path $run 'package'),
                '--version', $version, '--reviewer', [string](Get-KoumoriOption $Options 'Reviewer' 'project-owner'),
                '--reason', $reason, '--artifacts', (Join-Path $projectPath 'artifacts'))
        }
        'Install'
        {
            $package = [string](Get-KoumoriOption $Options 'Package' '')
            if (!$package) { throw 'Install 需要 -Package <已接受模型目录>。' }
            Add-Command '校验并安装已接受的模型，保留上一版回滚包' @('run', 'python', '-m', 'koumori.workflow',
                'install', '--root', $projectPath, '--package', (Resolve-KoumoriPath $projectPath $package))
        }
        default { throw "未知 Task：$Task" }
    }
    return $steps.ToArray()
}

function Invoke-KoumoriCommand
{
    param([Parameter(Mandatory)][string]$Executable, [string[]]$Arguments)
    $global:LASTEXITCODE = 0
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0)
    {
        $failure = [InvalidOperationException]::new("命令执行失败，退出码 $LASTEXITCODE：$Executable")
        $failure.Data['ExitCode'] = $LASTEXITCODE
        throw $failure
    }
}

function Invoke-KoumoriWorkflow
{
    param([Parameter(Mandatory)][string]$ProjectRoot, [Parameter(Mandatory)][object[]]$Plan)
    $projectPath = [IO.Path]::GetFullPath($ProjectRoot)
    $previousLocation = Get-Location
    $environment = @{
        UV_CACHE_DIR = (Join-Path $projectPath '.cache/uv')
        UV_PYTHON_INSTALL_DIR = (Join-Path $projectPath '.tools/python')
        TMPDIR = (Join-Path $projectPath '.cache/tmp')
        TMP = (Join-Path $projectPath '.cache/tmp')
        TEMP = (Join-Path $projectPath '.cache/tmp')
        TORCH_HOME = (Join-Path $projectPath '.cache/torch')
        XDG_CACHE_HOME = (Join-Path $projectPath '.cache')
        PYTHONUTF8 = '1'
        PYTHONIOENCODING = 'utf-8'
    }
    $previousEnvironment = @{}
    foreach ($name in $environment.Keys)
    {
        $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
    }
    try
    {
        Set-Location -LiteralPath $projectPath
        foreach ($name in $environment.Keys)
        {
            [Environment]::SetEnvironmentVariable($name, $environment[$name], 'Process')
        }
        [IO.Directory]::CreateDirectory($environment.TMPDIR) | Out-Null
        $uv = Get-Command uv -CommandType Application -ErrorAction Stop | Select-Object -First 1
        $requiresDevice = $false
        foreach ($step in $Plan)
        {
            for ($index = 1; $index -lt $step.Arguments.Count; $index++)
            {
                if ($step.Arguments[$index - 1] -eq '--device' -and $step.Arguments[$index] -eq 'auto')
                {
                    $requiresDevice = $true
                }
            }
        }
        $resolvedDevice = $null
        if ($requiresDevice)
        {
            $probe = @(Invoke-KoumoriCommand -Executable $uv.Source -Arguments @('run', 'python', '-m', 'koumori.workflow', 'device'))
            $resolvedDevice = [string]$probe[-1]
            if ($resolvedDevice -notin @('cpu', 'mps', 'cuda')) { throw "无法确定训练设备：$resolvedDevice" }
            Write-Host "训练设备：$resolvedDevice"
        }
        foreach ($step in $Plan)
        {
            Write-Host "`n$($step.Description)"
            $arguments = [string[]]$step.Arguments.Clone()
            for ($index = 1; $index -lt $arguments.Length; $index++)
            {
                if ($arguments[$index - 1] -eq '--device' -and $arguments[$index] -eq 'auto')
                {
                    $arguments[$index] = $resolvedDevice
                }
            }
            Invoke-KoumoriCommand -Executable $uv.Source -Arguments $arguments
        }
    }
    finally
    {
        foreach ($name in $previousEnvironment.Keys)
        {
            [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name], 'Process')
        }
        Set-Location -LiteralPath $previousLocation.Path
    }
}

Export-ModuleMember -Function Get-KoumoriWorkflowPlan, Invoke-KoumoriWorkflow, Invoke-KoumoriCommand
