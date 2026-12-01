[CmdletBinding()]
param([Parameter(Mandatory)][string]$Python, [switch]$OutputArm)
$ErrorActionPreference='Stop'
$base=$PSScriptRoot
$dir=Join-Path $base 'run'
New-Item -Force -ItemType Directory -Path $dir | Out-Null
if ($OutputArm) {
    $stages=@('train_output','evaluate')
    $arms=@('D')
    $report='report_output.py'
    $gateLog=Join-Path $dir 'resource-D.log'
} else {
    $stages=@('train_pair','evaluate')
    $arms=@('B','C')
    $report='report.py'
    $gateLog=Join-Path $dir 'resource.log'
}
$signal=Join-Path $dir 'yield-to-external-gpu'
$env:BC_YIELD_FILE=$signal
$env:CUDA_VISIBLE_DEVICES='0'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:PYTHONIOENCODING='utf-8'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
[Diagnostics.Process]::GetCurrentProcess().PriorityClass='BelowNormal'

function Note([string]$value) {
    $line="$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $value"
    Add-Content $gateLog $line -Encoding UTF8
    Write-Host $line
}
function Get-GpuApps {
    $items=& nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
    if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi application query failed' }
    foreach ($line in $items) {
        if ($line -match '^\s*(\d+),\s*(.+)$') {
            $number=[int]$Matches[1]
            $exe=[IO.Path]::GetFileName($Matches[2].Trim())
            # Codex and the user's editor have display contexts on this WDDM device.
            if ($exe -notin @('ChatGPT.exe','Trae.exe','dwm.exe')) { $number }
        }
    }
}
function Wait-Idle {
    $clean=0
    while ($clean -lt 3) {
        $external=@(Get-GpuApps)
        $metrics=& nvidia-smi --query-gpu=utilization.gpu,memory.free --format=csv,noheader,nounits
        if ($LASTEXITCODE -ne 0) { throw 'GPU utilization query failed' }
        $fields=($metrics | Select-Object -First 1) -split ','
        $cpu=(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
        $otherTrain=@(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
            Where-Object { $_.CommandLine -match '(?i)(?:^|[\s"\\/])(?:train\.py|train[_-][\w.-]+\.py|torchrun|torch\.distributed\.run)(?:[\s"]|$)' })
        $available=($external.Count -eq 0 -and $otherTrain.Count -eq 0 -and [int]$fields[0] -le 12 -and [int]$fields[1] -ge 3800 -and $cpu -le 25)
        if ($available) { $clean++; Start-Sleep -Seconds 2 }
        else { $clean=0; Note "Waiting: GPU util $($fields[0])%, free $($fields[1]) MiB, CPU $cpu%, compute PIDs $($external -join ','), training PIDs $($otherTrain.ProcessId -join ',')."; Start-Sleep -Seconds 15 }
    }
    Note "Three idle checks passed: GPU util $($fields[0])%, free $($fields[1]) MiB, CPU $cpu%."
}

# Holding an operating-system handle prevents two copies of this pipeline from
# writing the same checkpoints. The OS releases the lock even after a crash.
$lock=[IO.File]::Open((Join-Path $dir 'pipeline.lock'), 'OpenOrCreate','ReadWrite','None')
try {
    foreach ($stage in $stages) {
        foreach ($arm in $arms) {
            do {
                Wait-Idle
                if (Test-Path -LiteralPath $signal) { Remove-Item -LiteralPath $signal }
                $stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
                $logBase=Join-Path $dir "$stage-$arm-$stamp"
                $proc=Start-Process -FilePath $Python -ArgumentList @('-u',"$stage.py",'--device','cuda','--arm',$arm) -WorkingDirectory $base -WindowStyle Hidden -RedirectStandardOutput "$logBase.out" -RedirectStandardError "$logBase.err" -PassThru
                Note "Started $stage $arm with local GPU, PID $($proc.Id)."
                while (!$proc.WaitForExit(7000)) {
                    $ours=@($proc.Id) + @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($proc.Id)" | Select-Object -ExpandProperty ProcessId)
                    $other=@(Get-GpuApps | Where-Object {$_ -notin $ours})
                    if ($other.Count -and !(Test-Path -LiteralPath $signal)) {
                        Set-Content -LiteralPath $signal -Value 'Yield after a durable checkpoint.'
                        Note "Other GPU workload detected ($($other -join ',')); requested a checkpoint and release."
                    }
                }
                $code=$proc.ExitCode
                if ($code -notin @(0,75)) {
                    Get-Content -LiteralPath "$logBase.err" -Tail 18
                    throw "$stage $arm failed, exit code $code"
                }
                Note "$stage $arm exited with code $code."
            } while ($code -eq 75)
        }
    }
    & $Python (Join-Path $base $report)
    if ($LASTEXITCODE -ne 0) { throw 'Report generation failed' }
    Note 'Finished matched training, validation, and report.'
} finally { $lock.Dispose() }
