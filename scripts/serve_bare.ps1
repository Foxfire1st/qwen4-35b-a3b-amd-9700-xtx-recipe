<#
.SYNOPSIS
    Launch patched Strata (Patches 0001..0022) without hipBLASLt tuning table, running
    GSQ-RCO IQ3_XXS + Dec-7 Q4_0 MTP on AMD Radeon RX 7900 XTX (24 GiB).
    All 12 bit-exact RDNA3 wins, HIP slab arena, and Patch 0022 kernels are active by default;
    sets STRATA_RDNA_KQ_ALL=1 for full T=1..16 determinism on GSQ-RCO's 71 Q4_K/Q5_K dense tensors
    (Unsloth UD-IQ3_XXS has 0 Q4_K/Q5_K dense tensors and runs strictly 0-env bare).

.EXAMPLE
    .\scripts\serve_bare.ps1 -StrataExe C:\work\Strata\build-therock102\strata.exe -RocmBin C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel\bin -ModelDir C:\models\gsq-rco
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

$PackDir = Join-Path $ModelDir "pack-gsq-rco-iq3xxs-bf16ple"
$MtpDir = Join-Path $PackDir "mtp-gsq-dec7-q4_0-dvocab"
$PleGguf = Join-Path $ModelDir "ngram\Qwen4-35B-A3B-ngram-BF16.gguf"

# Clear any lingering STRATA_* variables; set ONLY STRATA_RDNA_KQ_ALL=1 (GSQ-RCO T=1..16 determinism fix).
Get-ChildItem Env:STRATA_* -ErrorAction SilentlyContinue | Remove-Item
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

Write-Host "Starting Strata GSQ-RCO IQ3_XXS (no-LT + STRATA_RDNA_KQ_ALL=1, --prefill $Prefill, ctx=$MaxContext, kv=$KvResident, spec-min-p=$SpecMinP) on http://${ListenHost}:${Port}"
& $StrataExe @ArgsList
