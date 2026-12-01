[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Python,
    [ValidateSet('Features','Smoke','StableExample')][Parameter(Mandatory)][string]$Stage
)

$ErrorActionPreference='Stop'
$here=$PSScriptRoot
$run=Join-Path $here 'run'
New-Item -ItemType Directory -Force -Path $run | Out-Null
$stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
$log=Join-Path $run "cpu-$Stage-$stamp.log"
$logical=[Environment]::ProcessorCount
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
[Diagnostics.Process]::GetCurrentProcess().PriorityClass='BelowNormal'

function Log([string]$message) {
    $line="$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $message"
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
    Write-Host $line
}

function TrainingJobs {
    Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe' OR Name='accelerate.exe' OR Name='torchrun.exe'" |
        Where-Object { $_.CommandLine -match '(?i)(?:^|[\s"''\\/])(?:train(?:ing)?(?:[_-][\w.-]+)?\.py|torchrun(?:\.exe)?|torch\.distributed\.run|accelerate(?:\.exe)?\s+launch)(?:[\s"''\x00]|$)' }
}

function CpuSnapshot {
    $snap=@{}
    foreach($proc in Get-Process -ErrorAction SilentlyContinue) {
        if ($proc.ProcessName -ne 'Idle' -and $null -ne $proc.CPU) {
            $snap[$proc.Id]=@($proc.ProcessName, $proc.CPU)
        }
    }
    return $snap
}

# System and resident services can be present on an idle PC. A training process,
# another sustained process near one logical core, or high total load defers launch.
$quiet=0
$lastReason=''
while ($quiet -lt 3) {
    $jobs=@(TrainingJobs)
    if ($jobs.Count -gt 0) {
        $reason='External training present: '+(($jobs.ProcessId | Sort-Object) -join ',')
        if ($lastReason -ne $reason) { Log $reason; $lastReason=$reason }
        $quiet=0
        Start-Sleep -Seconds 30
        continue
    }
    $watch=[Diagnostics.Stopwatch]::StartNew()
    $prev=CpuSnapshot
    Start-Sleep -Seconds 5
    $next=CpuSnapshot
    $seconds=$watch.Elapsed.TotalSeconds
    $total=0.0
    $hot=@()
    foreach ($k in $next.Keys) {
        if (!$prev.ContainsKey($k) -or $prev[$k][0] -ne $next[$k][0]) {continue}
        $used=([double]$next[$k][1]-[double]$prev[$k][1])/$seconds
        if ($used -le 0) {continue}
        $total+=$used
        if ($k -ne $PID -and $used -ge 0.60) { $hot+=("$($next[$k][0])($k)") }
    }
    $pct=100*$total/$logical
    $jobs=@(TrainingJobs)
    if ($jobs.Count -gt 0 -or $hot.Count -gt 0 -or $pct -gt 18) {
        Log ('Other load, sample {0:N1}% (hot: {1}; training: {2})' -f $pct,($hot -join ','),($jobs.ProcessId -join ','))
        $quiet=0
        continue
    }
    $quiet++
    Log ('Quiet sample {0}/3, CPU {1:N1}%, no training detected.' -f $quiet,$pct)
}
if ($Stage -eq 'StableExample') {
    $script=Join-Path $here 'features.py'
    $arglist=@('--output',$run,'--stable-example')
} elseif ($Stage -eq 'Features') {
    $script=Join-Path $here 'features.py'
    $arglist=@('--output',$run)
} else {
    $script=Join-Path $here 'smoke.py'
    $arglist=@('--out',$run)
}
if (!(Test-Path -LiteralPath $script)) {throw "Script missing: $script"}
Log "Starting $Stage on CPU only."
& $Python -u $script @arglist
if ($LASTEXITCODE -ne 0) {throw "$Stage exited with code $LASTEXITCODE"}
Log "Completed $Stage."
