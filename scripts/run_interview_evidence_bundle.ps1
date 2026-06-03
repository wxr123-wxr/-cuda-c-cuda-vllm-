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
$resumeScript = Join-Path $scriptRoot "run_resume_metrics.ps1"
$validationScript = Join-Path $scriptRoot "run_local_validation.ps1"
$serviceValidationScript = Join-Path $scriptRoot "run_service_validation.ps1"

if (-not $QwenInferBin) {
    $QwenInferBin = Join-Path $mytrueVllmRoot "build/Release/qwen_infer.exe"
}

if (-not $OutputRoot) {
    $OutputRoot = Join-Path $mytrueVllmRoot "reports/interview_evidence"
}

if (-not (Test-Path -LiteralPath $resumeScript -PathType Leaf)) {
    throw "resume metrics script not found: $resumeScript"
}

if (-not (Test-Path -LiteralPath $validationScript -PathType Leaf)) {
    throw "local validation script not found: $validationScript"
}

if (-not (Test-Path -LiteralPath $serviceValidationScript -PathType Leaf)) {
    throw "service validation script not found: $serviceValidationScript"
}

if (-not (Test-Path -LiteralPath $ModelDir -PathType Container)) {
    throw "model directory not found: $ModelDir"
}

if (-not (Test-Path -LiteralPath $QwenInferBin -PathType Leaf)) {
    throw "qwen_infer binary not found: $QwenInferBin"
}

$resolvedModelDir = (Resolve-Path -LiteralPath $ModelDir).Path
$resolvedQwenInferBin = (Resolve-Path -LiteralPath $QwenInferBin).Path

$timestamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$bundleDir = Join-Path $OutputRoot $timestamp
$resumeRoot = Join-Path $bundleDir "resume_metrics"
$validationRoot = Join-Path $bundleDir "local_validation"
$serviceValidationRoot = Join-Path $bundleDir "service_validation"

New-Item -ItemType Directory -Force -Path $bundleDir | Out-Null
New-Item -ItemType Directory -Force -Path $resumeRoot | Out-Null
New-Item -ItemType Directory -Force -Path $validationRoot | Out-Null
New-Item -ItemType Directory -Force -Path $serviceValidationRoot | Out-Null

$resumeParams = @{
    ModelDir = $resolvedModelDir
    QwenInferBin = $resolvedQwenInferBin
    OutputRoot = $resumeRoot
}

$validationParams = @{
    ModelDir = $resolvedModelDir
    QwenInferBin = $resolvedQwenInferBin
    OutputRoot = $validationRoot
}

$serviceValidationParams = @{
    ModelDir = $resolvedModelDir
    QwenInferBin = $resolvedQwenInferBin
    OutputRoot = $serviceValidationRoot
    ServiceEngineMode = "resident"
}

if ($SkipNsys) {
    $resumeParams["SkipNsys"] = $true
    $validationParams["SkipNsys"] = $true
}

Write-Host "Running resume metrics bundle..."
& $resumeScript @resumeParams | Out-Null

Write-Host "Running local validation bundle..."
& $validationScript @validationParams | Out-Null

Write-Host "Running service validation bundle..."
& $serviceValidationScript @serviceValidationParams | Out-Null

$resumeReportDir = Get-ChildItem -LiteralPath $resumeRoot -Directory |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
$validationReportDir = Get-ChildItem -LiteralPath $validationRoot -Directory |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
$serviceValidationReportDir = Get-ChildItem -LiteralPath $serviceValidationRoot -Directory |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if ($null -eq $resumeReportDir) {
    throw "resume metrics report directory was not produced"
}

if ($null -eq $validationReportDir) {
    throw "local validation report directory was not produced"
}

if ($null -eq $serviceValidationReportDir) {
    throw "service validation report directory was not produced"
}

$bundleIndex = @{
    generated_at = (Get-Date).ToString("o")
    model_dir = $resolvedModelDir
    qwen_infer_bin = $resolvedQwenInferBin
    resume_metrics_dir = $resumeReportDir.FullName
    local_validation_dir = $validationReportDir.FullName
    service_validation_dir = $serviceValidationReportDir.FullName
    service_engine_mode = "resident"
    resume_summary_json = (Join-Path $resumeReportDir.FullName "summary.json")
    resume_summary_md = (Join-Path $resumeReportDir.FullName "summary.md")
    local_validation_summary_json = (Join-Path $validationReportDir.FullName "summary.json")
    local_validation_summary_md = (Join-Path $validationReportDir.FullName "summary.md")
    nsys_summary_json = (Join-Path $validationReportDir.FullName "nsys_summary.json")
    service_summary_json = (Join-Path $serviceValidationReportDir.FullName "summary.json")
    service_summary_md = (Join-Path $serviceValidationReportDir.FullName "summary.md")
}

$bundleIndexPath = Join-Path $bundleDir "bundle_index.json"
$bundleIndex | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $bundleIndexPath -Encoding utf8

$bundleSummaryPath = Join-Path $bundleDir "bundle_summary.md"
$bundleSummary = @"
# Interview Evidence Bundle

- Generated at: $($bundleIndex.generated_at)
- Model dir: $($bundleIndex.model_dir)
- Runtime binary: $($bundleIndex.qwen_infer_bin)

## Resume Metrics

- Report dir: $($bundleIndex.resume_metrics_dir)
- Summary JSON: $($bundleIndex.resume_summary_json)
- Summary Markdown: $($bundleIndex.resume_summary_md)

Supports:

- headline resume metrics such as tokens/s, TTFT, TPOT, peak memory
- continuous vs static replay comparison
- paged runtime block utilization observations

## Local Validation

- Report dir: $($bundleIndex.local_validation_dir)
- Summary JSON: $($bundleIndex.local_validation_summary_json)
- Summary Markdown: $($bundleIndex.local_validation_summary_md)
- Nsight summary: $($bundleIndex.nsys_summary_json)

Supports:

- correctness-oriented local runtime validation
- packed-prefill / graph telemetry checks
- Nsight Systems hotspot evidence

## Service Validation

- Report dir: $($bundleIndex.service_validation_dir)
- Service engine mode: $($bundleIndex.service_engine_mode)
- Summary JSON: $($bundleIndex.service_summary_json)
- Summary Markdown: $($bundleIndex.service_summary_md)

Supports:

- service-level mixed sync / streaming request replay
- client-observed latency and stream TTFT aggregation
- service-side control-plane counter snapshotting
"@

Set-Content -LiteralPath $bundleSummaryPath -Value $bundleSummary -Encoding utf8

Write-Host "bundle written to $bundleDir"
Write-Host $bundleIndexPath
Write-Host $bundleSummaryPath
