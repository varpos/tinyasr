# Fetch the TinyASR model files needed to build tinyasr-cli. Idempotent:
# existing files with the expected size are skipped.
#
# Usage:
#   .\scripts\fetch-models.ps1           # via hf-mirror.com (default, CN-friendly)
#   .\scripts\fetch-models.ps1 -Direct   # via huggingface.co
#
# Models: TelegramMessenger/TinyASR (Apache-2.0).

[CmdletBinding()]
param(
    [switch]$Direct
)

$ErrorActionPreference = 'Stop'

$repo = Split-Path -Parent $PSScriptRoot
$modelDir = Join-Path $repo 'models'

$hostName = 'hf-mirror.com'
if ($Direct) { $hostName = 'huggingface.co' }
$baseUrl = "https://$hostName/TelegramMessenger/TinyASR/resolve/main/models"

# Expected sizes in bytes (HF API, verified 2026-12).
$models = @(
    @{ Name = 'zh.tzf.gz';          Size = 37248428 },
    @{ Name = 'en-es-it-pt.tzf.gz'; Size = 32201841 },
    @{ Name = 'silero_vad.onnx.gz'; Size = 1936861  }
)

if (-not (Test-Path $modelDir)) {
    New-Item -ItemType Directory -Path $modelDir | Out-Null
}

$failed = 0
foreach ($m in $models) {
    $dest = Join-Path $modelDir $m.Name
    if ((Test-Path $dest) -and ((Get-Item $dest).Length -eq $m.Size)) {
        Write-Host "[skip] $($m.Name) present ($($m.Size) bytes)"
        continue
    }
    $url = "$baseUrl/$($m.Name)"
    Write-Host "[get ] $url"
    curl.exe --fail --location --retry 2 --output $dest $url
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[fail] download error: $($m.Name)"
        $failed++
        continue
    }
    $actual = (Get-Item $dest).Length
    if ($actual -ne $m.Size) {
        Write-Host "[fail] size mismatch: $($m.Name) got $actual expected $($m.Size)"
        $failed++
    } else {
        Write-Host "[ok  ] $($m.Name) ($actual bytes)"
    }
}

if ($failed -gt 0) {
    Write-Host "$failed model(s) failed"
    exit 1
}
Write-Host 'all models ready'