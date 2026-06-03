param(
    [Parameter(Mandatory = $true)]
    [string]$ModelDir,

    [string]$QwenInferBin = "",

    [string]$OutputRoot = "",

    [switch]$SkipNsys
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$scriptRoot = $PSScriptRoot
$mytrueVllmRoot = Split-Path -Parent $scriptRoot
$projectRoot = Split-Path -Parent $mytrueVllmRoot
$benchmarkScript = Join-Path $scriptRoot "benchmark_resume_metrics.py"

if (-not $QwenInferBin) {
    $QwenInferBin = Join-Path $mytrueVllmRoot "build/Release/qwen_infer.exe"
}

if (-not $OutputRoot) {
    $OutputRoot = Join-Path $mytrueVllmRoot "reports/resume_metrics"
}

if (-not (Test-Path -LiteralPath $benchmarkScript -PathType Leaf)) {
    throw "benchmark script not found: $benchmarkScript"
}

if (-not (Test-Path -LiteralPath $QwenInferBin -PathType Leaf)) {
    throw "qwen_infer binary not found: $QwenInferBin"
}

if (-not (Test-Path -LiteralPath $ModelDir -PathType Container)) {
    throw "model directory not found: $ModelDir"
}

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    throw "nvidia-smi is required for resume metrics"
}

$resolvedModelDir = (Resolve-Path -LiteralPath $ModelDir).Path
$resolvedQwenInferBin = (Resolve-Path -LiteralPath $QwenInferBin).Path

$timestamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$outputDir = Join-Path $OutputRoot $timestamp
New-Item -ItemType Directory -Force -Path $outputDir | Out-Null

$command = @(
    "uv",
    "run",
    "--python",
    "3.12",
    "--no-project",
    "python",
    $benchmarkScript,
    "--model-dir",
    $resolvedModelDir,
    "--qwen-infer-bin",
    $resolvedQwenInferBin,
    "--output-dir",
    $outputDir
)

if ($SkipNsys) {
    $command += "--skip-nsys"
}

& $command[0] $command[1..($command.Length - 1)]

Write-Output $outputDir
