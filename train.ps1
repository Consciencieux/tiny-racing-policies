# 启动一次 Peak Racing v0.1.0 车手训练。
# 示例：
#   .\train.ps1
#   .\train.ps1 -Method m3_residual_ppo -Seed 11
#   .\train.ps1 -Pilot -Seed 7
#   .\train.ps1 -Check
param(
    [ValidateSet('m0_bc', 'm1_ppo', 'm2_bc_ppo', 'm3_residual_ppo')]
    [string]$Method = 'm1_ppo',
    [int]$Seed = 11,
    [switch]$Pilot,
    [switch]$Check
)

$ErrorActionPreference = 'Continue'
$Root = $PSScriptRoot
Set-Location -LiteralPath $Root

if ($Seed -lt 0) {
    throw "Seed 必须是非负整数。"
}

$env:UV_SYSTEM_CERTS = '1'
$env:UV_LINK_MODE = 'copy'
$env:PYTHONUNBUFFERED = '1'
if (-not $env:GODOT_BIN -or -not (Test-Path -LiteralPath $env:GODOT_BIN)) {
    $env:GODOT_BIN = 'D:\Program Files\Godot_v4.7.2-stable_mono_win64\Godot_v4.7.2-stable_mono_win64_console.exe'
}
if (-not (Test-Path -LiteralPath $env:GODOT_BIN)) {
    throw "找不到 Godot .NET 编辑器：$($env:GODOT_BIN)。设置 GODOT_BIN 后重试。"
}

$PeakCandidates = @(
    (Join-Path $Root '..\Peak-Racing'),
    'D:\Documents\Development\Peak-Racing'
)
$Peak = $null
foreach ($candidate in $PeakCandidates) {
    if (Test-Path -LiteralPath (Join-Path $candidate '.git')) {
        $Peak = (Resolve-Path -LiteralPath $candidate).Path
        break
    }
}
if (-not $Peak) {
    throw "找不到 Peak Racing 仓库。"
}

if (-not $Pilot -and $Method -in @('m0_bc', 'm2_bc_ppo')) {
    $manifest = Join-Path $Root 'data\demos\manifest.json'
    if (-not (Test-Path -LiteralPath $manifest)) {
        throw "M0 和 M2 需要示范集。先在本目录运行：uv run python -m peak_racing demos"
    }
}
if (-not $Pilot -and $Method -eq 'm2_bc_ppo') {
    $bc = Join-Path $Root "runs\main\m0_bc\seed_$Seed\complete.json"
    if (-not (Test-Path -LiteralPath $bc)) {
        throw "M2 需要同一种子的 M0 已经训练完成：$bc"
    }
}

Write-Host "安装 Python 依赖"
& uv sync --locked
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$World = Join-Path $Root '.racing\world'
$Manifest = Join-Path $World 'simulation.json'
if (-not (Test-Path -LiteralPath $Manifest)) {
    Write-Host "从 Peak Racing v0.1.0 构建训练工程：$Peak"
    & uv run python -u -m peak_racing prepare --peak-racing $Peak --output $World
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($Check) {
    Write-Host "检查车辆步进和 CUDA 前向计算"
    & uv run python -u -m peak_racing check --device cuda
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$LogDir = Join-Path $Root 'runs\logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
if ($Pilot) {
    $RunName = "pilot-seed$Seed"
    $TrainArgs = @('run', 'python', '-u', '-m', 'peak_racing', 'pilot', '--seed', "$Seed")
    $RunDir = Join-Path $Root "runs\pilot"
} else {
    $RunName = "$Method-seed$Seed"
    $TrainArgs = @('run', 'python', '-u', '-m', 'peak_racing', 'train', '--method', $Method, '--seed', "$Seed")
    $RunDir = Join-Path $Root "runs\main\$Method\seed_$Seed"
}
$Log = Join-Path $LogDir "$RunName-$Stamp.log"
$Latest = Join-Path $RunDir 'checkpoints\latest.zip'
$Complete = Join-Path $RunDir 'complete.json'
if (-not $Pilot -and (Test-Path -LiteralPath $Complete)) {
    Write-Host "这次运行已经完成：$RunDir"
    exit 0
}
if (-not $Pilot -and (Test-Path -LiteralPath $Latest)) {
    Write-Host "从最近的检查点继续：$RunDir"
    $TrainArgs = @('run', 'python', '-u', '-m', 'peak_racing', 'resume', '--run', $RunDir)
}
Write-Host "开始训练：$RunName"
Write-Host "日志：$Log"
Write-Host "运行目录：$RunDir"

$writer = [System.IO.StreamWriter]::new($Log, $false, [System.Text.UTF8Encoding]::new($false))
$writer.AutoFlush = $true
try {
    & uv @TrainArgs 2>&1 | ForEach-Object {
        $line = $_.ToString()
        $writer.WriteLine($line)
        Write-Output $line
    }
} finally {
    $writer.Dispose()
}
exit $LASTEXITCODE
