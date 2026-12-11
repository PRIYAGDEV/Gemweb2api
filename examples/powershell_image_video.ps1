<#
.SYNOPSIS
  Generate an image (Nano Banana 3) and a video job (Gemini Omni).

.EXAMPLE
  $env:GEMWEB2API_API_KEY = "YOUR_API_KEY"
  .\examples\powershell_image_video.ps1 "a red panda astronaut"
  .\examples\powershell_image_video.ps1 "waves at dawn" -Video -Duration 8

.NOTES
  Video needs a paid Google AI plan on the connected account; a free
  account gets a clear plan_limit error naming what is needed. Send
  -AutoFallback to use the best model/limits your plan can do - the
  substitution is always reported. Generated URLs can be short-lived,
  so open or download them promptly.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Prompt,
    [switch]$Video,
    [string]$Model,
    [int]$Duration = 8,
    [int]$N = 1,
    [string]$AspectRatio = "16:9",
    [switch]$AutoFallback,
    [string]$BaseUrl = $(if ($env:GEMWEB2API_BASE_URL) { $env:GEMWEB2API_BASE_URL } else { "http://localhost:8081/v1" })
)

$ErrorActionPreference = "Stop"
$BaseUrl = $BaseUrl.TrimEnd("/")
$headers = @{}
if ($env:GEMWEB2API_API_KEY) {
    $headers["Authorization"] = "Bearer $($env:GEMWEB2API_API_KEY)"
}

$plan = Invoke-RestMethod -Method Get -Uri "$BaseUrl/plan" -Headers $headers -TimeoutSec 30
Write-Host "Best connected plan: $($plan.best_plan) (max $($plan.limits.max_images) images, video up to $($plan.limits.max_video_seconds)s)"

if ($Video) {
    $payload = @{ prompt = $Prompt; duration = $Duration; aspect_ratio = $AspectRatio; auto_fallback = [bool]$AutoFallback }
    if ($Model) { $payload.model = $Model }
    $job = Invoke-RestMethod -Method Post -Uri "$BaseUrl/videos/generations" -Headers $headers `
        -ContentType "application/json" -Body ($payload | ConvertTo-Json) -TimeoutSec 60
    Write-Host "Job $($job.id): $($job.status)"
    while ($job.status -in @("queued", "running")) {
        Start-Sleep -Seconds 5
        $job = Invoke-RestMethod -Method Get -Uri "$BaseUrl/videos/$($job.id)" -Headers $headers -TimeoutSec 30
        Write-Host "  $($job.status)..."
    }
    if ($job.fallback) { Write-Host "Fallback: $($job.fallback.reason)" }
    if ($job.status -eq "succeeded") { $job.data.url }
    else { Write-Host "Failed: $($job.error.message)" -ForegroundColor Red; exit 1 }
} else {
    $payload = @{ prompt = $Prompt; n = $N; aspect_ratio = $AspectRatio; auto_fallback = [bool]$AutoFallback }
    if ($Model) { $payload.model = $Model }
    $result = Invoke-RestMethod -Method Post -Uri "$BaseUrl/images/generations" -Headers $headers `
        -ContentType "application/json" -Body ($payload | ConvertTo-Json) -TimeoutSec 600
    if ($result.fallback) { Write-Host "Fallback: $($result.fallback.reason)" }
    if ($result.note) { Write-Host $result.note }
    $result.data.url
}
