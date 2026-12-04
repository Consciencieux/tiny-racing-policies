# 启动或继续一个 Peak Racing 车手训练批次。
param(
    [ValidateSet('m0_bc', 'm1_ppo', 'm2_bc_ppo', 'm3_residual_ppo')]
    [string]$Method = 'm2_bc_ppo',
    [ValidateSet('state', 'vision')]
    [string]$Observation = 'state',
    [ValidateRange(0, 2147483647)]
    [int]$Seed,
    [ValidateSet('gamepad', 'keyboard', 'both')]
    [string]$InputMode,
    [ValidateSet('auto', 'cpu', 'cuda')]
    [string]$Device = 'auto',
    [string]$ResumeBatch,
    [string]$BcBatch,
    [string]$BaselineBatch,
    [string]$Config,
    [switch]$Pilot,
    [switch]$Check,
    [switch]$ChooseInputMode
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

if ($ChooseInputMode -and -not $ResumeBatch -and -not $PSBoundParameters.ContainsKey('Observation')) {
    do { $choice = Read-Host '[1] 256 维观测  [2] 纯视觉（回车选 1）' } until ($choice -in @('', '1', '2'))
    if ($choice -eq '2') { $Observation = 'vision' }
}
if ($ChooseInputMode -and -not $InputMode) {
    Write-Host '[1] 键盘车手'
    Write-Host '[2] 手柄车手'
    Write-Host '[3] 两个车手'
    do {
        $selection = Read-Host '选择要训练的车手（1、2 或 3，回车选手柄）'
    } until ($selection -in @('', '1', '2', '3'))
    $InputMode = switch ($selection) {
        '1' { 'keyboard' }
        '3' { 'both' }
        default { 'gamepad' }
    }
}

if ($ResumeBatch -and ($PSBoundParameters.ContainsKey('Method') -or $PSBoundParameters.ContainsKey('Seed') -or
        $Pilot -or $BcBatch -or $BaselineBatch -or $PSBoundParameters.ContainsKey('Observation') -or $Config -or $Check)) {
    throw '继续训练使用批次中保存的设置。可指定车手和计算设备。'
}
if ($ResumeBatch) {
    $ResumeBatch = (Resolve-Path -LiteralPath $ResumeBatch).Path
}
if ($BcBatch) {
    $BcBatch = (Resolve-Path -LiteralPath $BcBatch).Path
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

Write-Host '安装 Python 依赖'
& uv sync --locked
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$World = Join-Path $PSScriptRoot '.racing\player-world-v3'
if (-not $ResumeBatch -and -not (Test-Path -LiteralPath (Join-Path $World 'simulation.json'))) {
    $PeakCandidates = @(
        (Join-Path $PSScriptRoot '..\Peak-Racing'),
        'D:\Documents\Development\Peak-Racing'
    )
    $Peak = $PeakCandidates | Where-Object {
        Test-Path -LiteralPath (Join-Path $_ '.git')
    } | Select-Object -First 1
    if (-not $Peak) { throw '找不到 Peak Racing 仓库。' }
    Write-Host "从 Peak Racing v0.1.0 构建训练工程：$Peak"
    & uv run python -u -m peak_racing prepare --peak-racing $Peak --output $World
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($Check) {
    $modes = if ($InputMode -eq 'both') { 'keyboard', 'gamepad' } else { $InputMode }
    foreach ($mode in $modes) {
        $CheckArgs = @('run', 'python', '-u', '-m', 'peak_racing', 'check', '--device', $Device, '--observation', $Observation)
        if ($mode) { $CheckArgs += @('--input-mode', $mode) }
        if ($Config) { $CheckArgs += @('--config', $Config) }
        & uv @CheckArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    exit 0
}

$TrainArgs = @('run', 'python', '-u', '-m', 'peak_racing', 'batch', '--device', $Device)
if ($InputMode) { $TrainArgs += @('--input-mode', $InputMode) }
if ($ResumeBatch) {
    $TrainArgs += @('--resume', $ResumeBatch)
} else {
    $TrainArgs += @('--method', $Method, '--observation', $Observation)
    if ($BaselineBatch) { $TrainArgs += @('--baseline-batch', $BaselineBatch) }
    if ($PSBoundParameters.ContainsKey('Seed')) { $TrainArgs += @('--seed', "$Seed") }
    if ($Pilot) { $TrainArgs += '--pilot' }
    if ($BcBatch) { $TrainArgs += @('--bc-batch', $BcBatch) }
    if ($Config) { $TrainArgs += @('--config', $Config) }
}
& uv @TrainArgs
exit $LASTEXITCODE
