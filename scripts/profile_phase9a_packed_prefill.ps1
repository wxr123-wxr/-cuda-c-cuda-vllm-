param(
  [Parameter(Mandatory = $true)]
  [string]$ModelDir,

  [Parameter(Mandatory = $true)]
  [string]$RequestsJson,

  [ValidateSet("serial", "group", "cuda", "all")]
  [string]$Mode = "all",

  [string]$QwenInferBin = "mytrue_vllm/build/Release/qwen_infer.exe",
  [string]$OutputDir = "mytrue_vllm/tmp_phase9a_profiles",
  [int]$MaxRunningRequests = 2,
  [int]$MaxBatchTokens = 16,
  [int]$PrefillChunkTokens = 8,
  [switch]$RunProfiles
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$commonArgs = @(
  "--model-dir", $ModelDir,
  "--requests-json", $RequestsJson,
  "--kv-cache-backend", "paged",
  "--max-running-requests", "$MaxRunningRequests",
  "--max-batch-tokens", "$MaxBatchTokens",
  "--prefill-chunk-tokens", "$PrefillChunkTokens"
)

$profileSpecs = @(
  @{
    Name = "serial"
    Report = (Join-Path $OutputDir "packed_prefill_serial")
    Json = (Join-Path $OutputDir "packed_prefill_serial.steps.json")
    CommandFile = (Join-Path $OutputDir "packed_prefill_serial.command.txt")
  },
  @{
    Name = "group"
    Report = (Join-Path $OutputDir "packed_prefill_group")
    Json = (Join-Path $OutputDir "packed_prefill_group.steps.json")
    CommandFile = (Join-Path $OutputDir "packed_prefill_group.command.txt")
  },
  @{
    Name = "cuda"
    Report = (Join-Path $OutputDir "packed_prefill_cuda")
    Json = (Join-Path $OutputDir "packed_prefill_cuda.steps.json")
    CommandFile = (Join-Path $OutputDir "packed_prefill_cuda.command.txt")
  }
)

foreach ($spec in $profileSpecs) {
  $command = @(
    "nsys", "profile",
    "-o", $spec.Report,
    $QwenInferBin
  ) + $commonArgs + @(
    "--packed-prefill-execution-mode", $spec.Name,
    "--dump-steps-json", $spec.Json
  )

  $commandLine = ($command | ForEach-Object {
    if ($_ -match "\s") { '"' + $_ + '"' } else { $_ }
  }) -join " "

  Set-Content -Path $spec.CommandFile -Value $commandLine -Encoding UTF8
  Write-Host ("{0} profile command:" -f ($spec.Name.Substring(0, 1).ToUpper() + $spec.Name.Substring(1)))
  Write-Host $commandLine
  Write-Host ""
  Write-Host ("Saved template: {0}" -f $spec.CommandFile)
  Write-Host ""

  if (-not $RunProfiles) {
    continue
  }

  if ($Mode -ne "all" -and $Mode -ne $spec.Name) {
    continue
  }

  $commandArgs = @($command[1..($command.Length - 1)])
  & $command[0] $commandArgs
}
