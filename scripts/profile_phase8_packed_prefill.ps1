param(
  [Parameter(Mandatory = $true)]
  [string]$ModelDir,

  [Parameter(Mandatory = $true)]
  [string]$RequestsJson,

  [string]$QwenInferBin = "mytrue_vllm/build/Release/qwen_infer.exe",
  [string]$OutputDir = "mytrue_vllm/tmp_phase8_profiles",
  [int]$MaxRunningRequests = 2,
  [int]$MaxBatchTokens = 16,
  [int]$PrefillChunkTokens = 8,
  [switch]$RunProfiles
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$serialReport = Join-Path $OutputDir "packed_prefill_serial"
$groupReport = Join-Path $OutputDir "packed_prefill_group"
$serialJson = Join-Path $OutputDir "packed_prefill_serial.steps.json"
$groupJson = Join-Path $OutputDir "packed_prefill_group.steps.json"
$serialCmdFile = Join-Path $OutputDir "packed_prefill_serial.command.txt"
$groupCmdFile = Join-Path $OutputDir "packed_prefill_group.command.txt"

$commonArgs = @(
  "--model-dir", $ModelDir,
  "--requests-json", $RequestsJson,
  "--kv-cache-backend", "paged",
  "--max-running-requests", "$MaxRunningRequests",
  "--max-batch-tokens", "$MaxBatchTokens",
  "--prefill-chunk-tokens", "$PrefillChunkTokens"
)

$serialCommand = @(
  "nsys", "profile",
  "-o", $serialReport,
  $QwenInferBin
) + $commonArgs + @(
  "--packed-prefill-execution-mode", "serial",
  "--dump-steps-json", $serialJson
)

$groupCommand = @(
  "nsys", "profile",
  "-o", $groupReport,
  $QwenInferBin
) + $commonArgs + @(
  "--packed-prefill-execution-mode", "group",
  "--dump-steps-json", $groupJson
)

$serialCommandLine = ($serialCommand | ForEach-Object {
  if ($_ -match "\s") { '"' + $_ + '"' } else { $_ }
}) -join " "
$groupCommandLine = ($groupCommand | ForEach-Object {
  if ($_ -match "\s") { '"' + $_ + '"' } else { $_ }
}) -join " "

Set-Content -Path $serialCmdFile -Value $serialCommandLine -Encoding UTF8
Set-Content -Path $groupCmdFile -Value $groupCommandLine -Encoding UTF8

Write-Host "Serial profile command:"
Write-Host $serialCommandLine
Write-Host ""
Write-Host "Group profile command:"
Write-Host $groupCommandLine
Write-Host ""
Write-Host "Saved command templates:"
Write-Host "  $serialCmdFile"
Write-Host "  $groupCmdFile"

if ($RunProfiles) {
  $serialArgs = @($serialCommand[1..($serialCommand.Length - 1)])
  $groupArgs = @($groupCommand[1..($groupCommand.Length - 1)])
  & $serialCommand[0] $serialArgs
  & $groupCommand[0] $groupArgs
}
