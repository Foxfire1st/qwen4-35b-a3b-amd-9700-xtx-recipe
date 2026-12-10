<#
.SYNOPSIS
    Launch patched Strata (Patches 0001..0022) with the recommended GSQ-RCO profile
    (GSQ-RCO IQ3_XXS + Dec-7 Q4_0 MTP + 75-row gfx1100 hipBLASLt tuning + STRATA_RDNA_KQ_ALL=1
    determinism/FP64 accuracy fix + --prefill 8192) on AMD Radeon RX 7900 XTX (24 GiB).

.EXAMPLE
    .\scripts\serve_lt75.ps1 -StrataExe C:\work\Strata\build-therock102\strata.exe -RocmBin C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel\bin -ModelDir C:\models\gsq-rco -Prefill 8192
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string]$StrataExe,
    [Parameter(Mandatory = $true)] [string]$RocmBin,
    [Parameter(Mandatory = $true)] [string]$ModelDir,
    [ValidateSet(4096, 8192)] [int]$Prefill = 8192,
    [int]$MaxContext = 131072,
    [int]$KvResident = 131072,
    [double]$SpecMinP = 0.50,
    [string]$ListenHost = "127.0.0.1",
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"
$RecipeDir = Split-Path -Parent $PSScriptRoot
$TuningFile = Join-Path $RecipeDir "tuning\gfx1100-hipblaslt-100500-qwen4-2048-75row.txt"
if (-not (Test-Path $TuningFile)) {
    throw "Tuning table missing: $TuningFile"
}

$PackDir = Join-Path $ModelDir "pack-gsq-rco-iq3xxs-bf16ple"
$MtpDir = Join-Path $PackDir "mtp-gsq-dec7-q4_0-dvocab"
$PleGguf = Join-Path $ModelDir "ngram\Qwen4-35B-A3B-ngram-BF16.gguf"

# Start from a clean STRATA_* slate and set STRATA_HIPBLASLT_TUNING + STRATA_RDNA_KQ_ALL=1
# (determinism + FP64 accuracy fix for GSQ-RCO's 71 Q4_K/Q5_K dense tensors across T=1..16).
Get-ChildItem Env:STRATA_* -ErrorAction SilentlyContinue | Remove-Item
$env:STRATA_HIPBLASLT_TUNING = $TuningFile
$env:STRATA_RDNA_KQ_ALL = "1"
$env:PATH = "$RocmBin;$env:PATH"

$ArgsList = @(
    "serve",
    "--pack", $PackDir,
    "--native", (Join-Path $PackDir "qwen4-35b-a3b-gsq-rco-iq3xxs-trunk40.gguf"),
    "--native-dense-gguf", (Join-Path $PackDir "qwen4-35b-a3b-gsq-rco-iq3xxs-trunk40.gguf"),
    "--ple-gguf", $PleGguf,
    "--expert-profile", (Join-Path $ModelDir "expert-profile-40x256.bin"),
    "--expert-cache", "10240",
    "--max-context", "$MaxContext",
    "--kv", "int8",
    "--kv-resident", "$KvResident",
    "--vram-reserve-mib", "1536",
    "--ple-io", "direct",
    "--prefill", "$Prefill",
    "--mtp", $MtpDir,
    "--spec", "7",
    "--spec-min-p", "$SpecMinP",
    "--lookup-chain", "4",
    "--host", $ListenHost,
    "--port", "$Port"
)

Write-Host "Starting Strata GSQ-RCO IQ3_XXS (LT75 + STRATA_RDNA_KQ_ALL=1, --prefill $Prefill, ctx=$MaxContext, kv=$KvResident, spec-min-p=$SpecMinP) on http://${ListenHost}:${Port}"
Write-Host "  STRATA_HIPBLASLT_TUNING=$TuningFile"
Write-Host "  STRATA_RDNA_KQ_ALL=1"
& $StrataExe @ArgsList
