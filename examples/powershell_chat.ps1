<#
.SYNOPSIS
  One chat request to your Gemweb2api gateway; prints the answer.

.EXAMPLE
  $env:GEMWEB2API_API_KEY = "the key from your config.json"
  .\examples\powershell_chat.ps1 "Explain MCP in two lines"
  .\examples\powershell_chat.ps1 -Model gemini-4-neon -System "Be brief." "What is 2+2?"

.NOTES
  Windows PowerShell 5.1 and PowerShell 7 both work. The body is sent
  as UTF-8 bytes on purpose: PowerShell 5.1 would otherwise mangle
  non-English text. Optional env: GEMWEB2API_BASE_URL,
  GEMWEB2API_MODEL. For word-by-word output see powershell_streaming.ps1.
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Prompt,
    [string]$Model = $env:GEMWEB2API_MODEL,
    [string]$System,
    [string]$BaseUrl = $(if ($env:GEMWEB2API_BASE_URL) { $env:GEMWEB2API_BASE_URL } else { "http://localhost:8081/v1" }),
    [int]$TimeoutSec = 300
)

$ErrorActionPreference = "Stop"
# Show Unicode answers correctly in the console.
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}

$text = ($Prompt -join " ").Trim()
if (-not $text) { $text = "Say hello in one short sentence." }
$BaseUrl = $BaseUrl.TrimEnd("/")

$messages = @()
if ($System) { $messages += @{ role = "system"; content = $System } }
$messages += @{ role = "user"; content = $text }

$body = @{ messages = $messages; stream = $false }
if ($Model) { $body["model"] = $Model }
$json = $body | ConvertTo-Json -Depth 10
$bytes = [System.Text.Encoding]::UTF8.GetBytes($json)

$headers = @{}
if ($env:GEMWEB2API_API_KEY) {
    $headers["Authorization"] = "Bearer $($env:GEMWEB2API_API_KEY)"
}

try {
    $result = Invoke-RestMethod -Method Post -Uri "$BaseUrl/chat/completions" `
        -Headers $headers -ContentType "application/json; charset=utf-8" `
        -Body $bytes -TimeoutSec $TimeoutSec
} catch {
    Write-Host "Chat request to $BaseUrl failed." -ForegroundColor Red
    Write-Host $_.Exception.Message
    if ($_.ErrorDetails.Message) { Write-Host $_.ErrorDetails.Message }
    Write-Host "Is the server running (run.bat)? Is GEMWEB2API_API_KEY set? Try doctor.bat."
    exit 1
}

$answer = $result.choices[0].message.content
if ($answer) { Write-Output $answer } else { Write-Output "(the gateway returned no text)" }
