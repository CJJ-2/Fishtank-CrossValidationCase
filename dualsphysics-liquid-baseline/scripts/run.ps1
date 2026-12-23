<#
.SYNOPSIS
  Runs the DualSPHysics tilting-fishtank case end to end on Windows (replaces run_wsl.ps1 + Allrun).

  GenCase -> DualSPHysics (GPU by default) -> PartVTK + IsoSurface -> postprocess.py (ParaView files in
  OpenFOAM coordinates + metrics) -> render_simulation.py (MP4, GIF, storyboard, metrics chart).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Telemetry
  powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Cpu -Clean
  powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1 -PostOnly
#>
param(
    [string]$Case = 'fishtank_pour',
    [switch]$Cpu,
    [switch]$Clean,        # delete an existing out\ folder first (otherwise the run refuses to overwrite it)
    [switch]$PostOnly,     # skip GenCase + solver, redo ParaView export, metrics and renders
    [switch]$NoRender,
    [switch]$Telemetry,    # log nvidia-smi once per second to results\full_sim_gpu_telemetry.csv
    [string]$DsphRoot = $(if ($env:DSPH_ROOT) { $env:DSPH_ROOT } else { 'C:\RAiD\DualSPHysics_v5.4.3\DualSPHysics_v5.4' })
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$CaseDir = Join-Path $Root "cases\$Case"
$Out = Join-Path $CaseDir 'out'
$Results = Join-Path $Root 'results'
$Bin = Join-Path $DsphRoot 'bin\windows'
$GenCase = Join-Path $Bin 'GenCase_win64.exe'
$Solver = Join-Path $Bin $(if ($Cpu) { 'DualSPHysics5.4CPU_win64.exe' } else { 'DualSPHysics5.4_win64.exe' })
$PartVtk = Join-Path $Bin 'PartVTK_win64.exe'
$IsoSurf = Join-Path $Bin 'IsoSurface_win64.exe'
$Py = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { $Py = 'python' }
foreach ($exe in @($GenCase, $Solver, $PartVtk, $IsoSurf)) {
    if (-not (Test-Path $exe)) { throw "Not found: $exe (set -DsphRoot or `$env:DSPH_ROOT)" }
}
if (-not (Test-Path (Join-Path $CaseDir 'fishtank_pour_Def.xml'))) {
    throw "No case in $CaseDir. Run: python scripts\generate_case.py --case-dir cases\$Case"
}

function Invoke-Native([string]$Program, [string[]]$Arguments, [string]$Log) {
    Write-Host "> $(Split-Path -Leaf $Program) $($Arguments -join ' ')"
    if ($Log) { & $Program @Arguments *> $Log } else { & $Program @Arguments }
    if ($LASTEXITCODE -ne 0) { throw "Failed (exit $LASTEXITCODE): $Program$(if ($Log) { " - see $Log" })" }
}

if (-not $PostOnly) {
    if (Test-Path $Out) {
        if (-not $Clean) { throw "$Out already exists. Use -Clean to replace it or -PostOnly to re-export it." }
        Remove-Item -Recurse -Force $Out
    }
    New-Item -ItemType Directory -Force $Out | Out-Null
    New-Item -ItemType Directory -Force $Results | Out-Null
    Copy-Item (Join-Path $CaseDir 'tilt_motion.csv') $Out

    Write-Host "[run] GenCase (particles + mDBC normals)..."
    Invoke-Native $GenCase @("$CaseDir\fishtank_pour_Def", "$Out\fishtank_pour", '-save:all') "$Out\log.GenCase"

    $smi = $null
    if ($Telemetry -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        $csv = Join-Path $Results 'full_sim_gpu_telemetry.csv'
        $smi = Start-Process nvidia-smi -NoNewWindow -PassThru -RedirectStandardOutput $csv -ArgumentList @(
            '--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw', '--format=csv', '-l', '1')
    }
    Write-Host "[run] DualSPHysics $(if ($Cpu) { 'CPU' } else { 'GPU' })..."
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try {
        $solverArgs = @("$Out\fishtank_pour", $Out, '-dirdataout', 'data', '-svres')
        if (-not $Cpu) { $solverArgs = @('-gpu') + $solverArgs }
        Invoke-Native $Solver $solverArgs "$Out\log.DualSPHysics"
    } finally {
        $sw.Stop()
        if ($smi -and -not $smi.HasExited) { Stop-Process -Id $smi.Id -Force }
    }
    @{ mode = $(if ($Cpu) { 'cpu' } else { 'gpu' }); wall_clock_s = [math]::Round($sw.Elapsed.TotalSeconds, 1) } |
        ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $Out 'run_timing.json')
    Write-Host ("[run] Solver wall clock: {0:N0} s" -f $sw.Elapsed.TotalSeconds)
}

Write-Host "[run] Exporting particles and free surface (PartVTK, IsoSurface)..."
$raw = Join-Path $Out 'vtk_raw'
New-Item -ItemType Directory -Force $raw | Out-Null
Invoke-Native $PartVtk @('-dirdata', "$Out\data", '-savevtk', "$raw\Fluid", '-onlytype:-all,+fluid', '-vars:+vel,+rhop,+press') "$Out\log.PartVTK"
Invoke-Native $IsoSurf @('-dirdata', "$Out\data", '-saveiso', "$raw\Surface", '-onlytype:-all,+fluid', '-vars:+vel') "$Out\log.IsoSurface"

Write-Host "[run] Converting to OpenFOAM coordinates for ParaView + computing metrics..."
Invoke-Native $Py @("$Root\scripts\postprocess.py", '--case-dir', $CaseDir, '--results-dir', $Results)
if (-not $NoRender) {
    Write-Host "[run] Rendering MP4 / GIF / storyboard / metrics chart..."
    Invoke-Native $Py @("$Root\scripts\render_simulation.py", '--case-dir', $CaseDir, '--results-dir', $Results)
}
Write-Host "[run] Complete. ParaView: open $Out\paraview\fluid.pvd, water_surface.pvd and tank.pvd"
