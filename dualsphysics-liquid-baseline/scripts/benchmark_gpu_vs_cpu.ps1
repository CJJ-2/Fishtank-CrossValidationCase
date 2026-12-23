<#
.SYNOPSIS
  Apples-to-apples DualSPHysics GPU vs CPU benchmark (port of benchmark_gpu_vs_cpu.sh).

  Generates the fishtank case at the chosen resolution in cases\_bench_<res>, then runs the same
  fixed number of fixed-dt steps on the GPU and on the CPU (OpenMP, all threads, or -Threads n),
  logging nvidia-smi during the GPU run. Writes results\benchmark_gpu_vs_cpu.csv.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\scripts\benchmark_gpu_vs_cpu.ps1 -Resolution baseline -Steps 200
#>
param(
    [ValidateSet('coarse', 'baseline', 'fine')][string]$Resolution = 'baseline',
    [int]$Steps = 200,
    [double]$Dt = 4e-5,
    [int[]]$Threads = @(0, 1),   # CPU runs: 0 = all hardware threads
    [string]$DsphRoot = $(if ($env:DSPH_ROOT) { $env:DSPH_ROOT } else { 'C:\RAiD\DualSPHysics_v5.4.3\DualSPHysics_v5.4' })
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Bin = Join-Path $DsphRoot 'bin\windows'
$Py = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { $Py = 'python' }
$Bench = Join-Path $Root "cases\_bench_$Resolution"
$Results = Join-Path $Root 'results'
New-Item -ItemType Directory -Force $Results | Out-Null
if (Test-Path $Bench) { Remove-Item -Recurse -Force $Bench }

& $Py "$Root\scripts\generate_case.py" --case-dir $Bench --resolution $Resolution | Out-Host
$gen = Join-Path $Bench 'gen'
New-Item -ItemType Directory -Force $gen | Out-Null
Copy-Item "$Bench\tilt_motion.csv" $gen
& (Join-Path $Bin 'GenCase_win64.exe') "$Bench\fishtank_pour_Def" "$gen\fishtank_pour" -save:all *> "$gen\log.GenCase"
if ($LASTEXITCODE -ne 0) { throw "GenCase failed" }
# Fixed dt so every configuration integrates exactly the same steps (DtFixed is an XML-only parameter).
$xml = "$gen\fishtank_pour.xml"
[IO.File]::WriteAllText($xml, ((Get-Content -Raw $xml) -replace 'key="DtFixed" value="0"', "key=`"DtFixed`" value=`"$Dt`""))
$np = (Select-String -Path "$gen\log.GenCase" -Pattern 'Total particles: ([\d,]+)').Matches[0].Groups[1].Value
$tmax = $Steps * $Dt

$configs = @(@{ Name = 'GPU (CUDA)'; Exe = 'DualSPHysics5.4_win64.exe'; Args = @('-gpu'); Tag = 'gpu' })
foreach ($t in $Threads) {
    $label = if ($t -eq 0) { 'CPU (OpenMP, all threads)' } else { "CPU ($t thread$(if ($t -gt 1) {'s'}))" }
    $configs += @{ Name = $label; Exe = 'DualSPHysics5.4CPU_win64.exe'; Args = @('-cpu', "-ompthreads:$t"); Tag = "cpu$t" }
}

$rows = @()
foreach ($c in $configs) {
    $run = Join-Path $Bench $c.Tag
    New-Item -ItemType Directory -Force $run | Out-Null
    Copy-Item "$gen\*" $run -Recurse
    $smi = $null
    if ($c.Tag -eq 'gpu' -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        $smi = Start-Process nvidia-smi -NoNewWindow -PassThru -RedirectStandardOutput "$run\gpu_telemetry.csv" -ArgumentList @(
            '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw', '--format=csv,noheader,nounits', '-l', '1')
    }
    Write-Host "[bench] $($c.Name): $Steps steps, dt = $Dt s, $np particles"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    & (Join-Path $Bin $c.Exe) @($c.Args) "$run\fishtank_pour" $run -dirdataout data "-tmax:$tmax" "-tout:$tmax" -sv:none *> "$run\log.DualSPHysics"
    $code = $LASTEXITCODE
    $sw.Stop()
    if ($smi -and -not $smi.HasExited) { Stop-Process -Id $smi.Id -Force }
    if ($code -ne 0) { throw "$($c.Name) failed (exit $code), see $run\log.DualSPHysics" }
    $sim = (Select-String -Path "$run\Run.out" -Pattern 'Simulation runtime\.+:?\s*([\d.]+)' -ErrorAction SilentlyContinue)
    $simS = if ($sim) { [double]$sim.Matches[0].Groups[1].Value } else { [double]::NaN }
    $row = [ordered]@{ config = $c.Name; particles = $np; steps = $Steps; dt = $Dt; wall_clock_s = [math]::Round($sw.Elapsed.TotalSeconds, 2); solver_runtime_s = $simS }
    if (Test-Path "$run\gpu_telemetry.csv") {
        $tel = Import-Csv "$run\gpu_telemetry.csv" -Header ts, util, mem, power
        $row.gpu_util_avg = [math]::Round(($tel | Measure-Object -Property util -Average).Average, 1)
        $row.gpu_util_peak = ($tel | Measure-Object -Property util -Maximum).Maximum
        $row.vram_peak_mib = ($tel | Measure-Object -Property mem -Maximum).Maximum
        $row.power_peak_w = ($tel | Measure-Object -Property power -Maximum).Maximum
    }
    $rows += [pscustomobject]$row
}
$base = ($rows | Where-Object { $_.config -like 'CPU (1 thread)' } | Select-Object -First 1)
foreach ($r in $rows) {
    $r | Add-Member -NotePropertyName speedup_vs_1core -NotePropertyValue $(if ($base) { [math]::Round($base.solver_runtime_s / $r.solver_runtime_s, 2) } else { '' })
}
$rows | Format-Table -AutoSize | Out-Host
$rows | Export-Csv -NoTypeInformation -Encoding utf8 (Join-Path $Results "benchmark_gpu_vs_cpu_$Resolution.csv")
Write-Host "[bench] Wrote results\benchmark_gpu_vs_cpu_$Resolution.csv"
