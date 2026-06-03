param(
    [Parameter(Mandatory = $true)]
    [string]$ModelDir,

    [ValidateSet("oneshot", "resident")]
    [string]$ServiceEngineMode = "resident",

    [string]$QwenInferBin = "",

    [string]$WorkloadJson = "",

    [string]$OutputRoot = "",

    [string]$ListenHost = "127.0.0.1",

    [int]$Port = 18083
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Test-LoopbackPortAvailable {
    param(
        [Parameter(Mandatory = $true)]
        [int]$CandidatePort
    )

    $listener = $null
    try {
        $listener = [System.Net.Sockets.TcpListener]::new(
            [System.Net.IPAddress]::Loopback,
            $CandidatePort
        )
        $listener.Start()
        return $true
    }
    catch {
        return $false
    }
    finally {
        if ($null -ne $listener) {
            $listener.Stop()
        }
    }
}

$scriptRoot = $PSScriptRoot
$mytrueVllmRoot = Split-Path -Parent $scriptRoot
$serviceScript = Join-Path $scriptRoot "run_inference_service.py"
$benchmarkScript = Join-Path $scriptRoot "benchmark_inference_service.py"

if (-not $QwenInferBin) {
    $QwenInferBin = Join-Path $mytrueVllmRoot "build/Release/qwen_infer.exe"
}

if (-not $WorkloadJson) {
    $WorkloadJson = Join-Path $mytrueVllmRoot "tests/fixtures/service/mixed_generate_workload.json"
}

if (-not $OutputRoot) {
    $OutputRoot = Join-Path $mytrueVllmRoot "reports/service_validation"
}

if (-not (Test-Path -LiteralPath $ModelDir -PathType Container)) {
    throw "model directory not found: $ModelDir"
}

if (-not (Test-Path -LiteralPath $QwenInferBin -PathType Leaf)) {
    throw "qwen_infer binary not found: $QwenInferBin"
}

if (-not (Test-Path -LiteralPath $WorkloadJson -PathType Leaf)) {
    throw "workload json not found: $WorkloadJson"
}

$resolvedModelDir = (Resolve-Path -LiteralPath $ModelDir).Path
$resolvedQwenInferBin = (Resolve-Path -LiteralPath $QwenInferBin).Path
$resolvedWorkloadJson = (Resolve-Path -LiteralPath $WorkloadJson).Path

$timestamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$outputDir = Join-Path $OutputRoot $timestamp
$serviceRunDir = Join-Path $outputDir "service_runs"
New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
New-Item -ItemType Directory -Force -Path $serviceRunDir | Out-Null

$serviceStdout = Join-Path $outputDir "service_stdout.log"
$serviceStderr = Join-Path $outputDir "service_stderr.log"
$selectedPort = $null
for ($offset = 0; $offset -lt 32; $offset++) {
    $candidatePort = $Port + $offset
    if (Test-LoopbackPortAvailable -CandidatePort $candidatePort) {
        $selectedPort = $candidatePort
        break
    }
}

if ($null -eq $selectedPort) {
    throw "could not find an available loopback port starting from $Port"
}

$baseUrl = "http://$ListenHost`:$selectedPort"

$gpuName = $env:MYTRUE_VLLM_GPU_NAME
if (-not $gpuName -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $gpuName = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1
}
if (-not $gpuName) {
    $gpuName = "unknown"
}

$serviceArgs = @(
    "run",
    "--python",
    "3.12",
    "--no-project",
    "--with",
    "fastapi",
    "--with",
    "uvicorn",
    "--with",
    "transformers",
    "python",
    $serviceScript,
    "--model-dir",
    $resolvedModelDir,
    "--qwen-infer-bin",
    $resolvedQwenInferBin,
    "--host",
    $ListenHost,
    "--port",
    "$selectedPort",
    "--service-engine-mode",
    $ServiceEngineMode,
    "--work-dir",
    $serviceRunDir
)

$serviceProcess = $null
try {
    $serviceProcess = Start-Process `
        -FilePath "uv" `
        -ArgumentList $serviceArgs `
        -RedirectStandardOutput $serviceStdout `
        -RedirectStandardError $serviceStderr `
        -PassThru `
        -WindowStyle Hidden

    $ready = $false
    for ($attempt = 0; $attempt -lt 120; $attempt++) {
        if ($serviceProcess.HasExited) {
            throw "service process exited early. stderr: $(Get-Content -LiteralPath $serviceStderr -Raw)"
        }
        try {
            $response = Invoke-WebRequest -Uri "$baseUrl/healthz" -UseBasicParsing -TimeoutSec 2
            if ($response.StatusCode -eq 200) {
                $ready = $true
                break
            }
        }
        catch {
        }
        Start-Sleep -Milliseconds 500
    }

    if (-not $ready) {
        throw "service health check did not become ready in time"
    }

    $benchmarkCommand = @(
        "run",
        "--python",
        "3.12",
        "--no-project",
        "python",
        $benchmarkScript,
        "--base-url",
        $baseUrl,
        "--workload-json",
        $resolvedWorkloadJson,
        "--output-dir",
        $outputDir,
        "--timeout-s",
        "120",
        "--model-dir",
        $resolvedModelDir,
        "--gpu-name",
        "$gpuName",
        "--service-engine-mode",
        $ServiceEngineMode
    )

    & "uv" @benchmarkCommand
    if ($LASTEXITCODE -ne 0) {
        throw "benchmark_inference_service.py exited with code $LASTEXITCODE"
    }
}
finally {
    if ($null -ne $serviceProcess -and -not $serviceProcess.HasExited) {
        & taskkill /PID $serviceProcess.Id /T /F 2>$null | Out-Null
    }
}

if (-not (Test-Path -LiteralPath (Join-Path $outputDir "summary.json") -PathType Leaf)) {
    throw "service validation summary.json was not produced"
}

Write-Host "report written to $outputDir"
Write-Host (Join-Path $outputDir "summary.json")
Write-Host (Join-Path $outputDir "summary.md")
