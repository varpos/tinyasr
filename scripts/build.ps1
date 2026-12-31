# One-shot build of tinyasr-cli:
#   1. ensure model files exist (auto-runs fetch-models.ps1 when missing)
#   2. cargo build --release
#   3. report exe size; optionally deploy the exe (-DeployDir)
#
# Usage:
#   .\scripts\build.ps1
#   .\scripts\build.ps1 -DeployDir D:\somewhere
#   .\scripts\build.ps1 -NoFetch        # fail instead of auto-downloading models

[CmdletBinding()]
param(
    [string]$DeployDir,
    [switch]$NoFetch
)

$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot

# 1. models
$modelNames = @('zh.tzf.gz', 'en-es-it-pt.tzf.gz', 'silero_vad.onnx.gz')
$missing = @()
foreach ($n in $modelNames) {
    if (-not (Test-Path (Join-Path $repo "models/$n"))) { $missing += $n }
}
if ($missing.Count -gt 0) {
    Write-Host "missing models: $($missing -join ', ')"
    if ($NoFetch) {
        Write-Host '[fail] run scripts/fetch-models.ps1 first (or drop -NoFetch)'
        exit 1
    }
    & (Join-Path $PSScriptRoot 'fetch-models.ps1')
    if ($LASTEXITCODE -ne 0) {
        Write-Host '[fail] fetch-models.ps1 failed'
        exit 1
    }
}

# 2. build (cargo may not be on PATH; fall back to the rustup default location)
$cargo = Get-Command cargo -ErrorAction SilentlyContinue
if (-not $cargo) {
    $fallback = Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe'
    if (Test-Path $fallback) { $cargo = $fallback }
}
if (-not $cargo) {
    Write-Host '[fail] cargo not found - install the Rust toolchain: https://rustup.rs'
    exit 1
}

Push-Location $repo
try {
    & $cargo build --release
    $buildExit = $LASTEXITCODE
} finally {
    Pop-Location
}
if ($buildExit -ne 0) {
    Write-Host "[fail] cargo build failed (exit $buildExit)"
    exit 1
}

# 3. report + optional deploy
$exe = Join-Path $repo 'target/release/tinyasr-cli.exe'
if (-not (Test-Path $exe)) {
    Write-Host '[fail] build finished but target/release/tinyasr-cli.exe not found'
    exit 1
}
$mb = [math]::Round((Get-Item $exe).Length / 1MB, 1)
Write-Host "build ok: $exe ($mb MB)"

if ($DeployDir) {
    if (-not (Test-Path $DeployDir)) {
        New-Item -ItemType Directory -Path $DeployDir -Force | Out-Null
    }
    Copy-Item $exe (Join-Path $DeployDir 'tinyasr-cli.exe') -Force
    Write-Host "deployed: $DeployDir\tinyasr-cli.exe"
}