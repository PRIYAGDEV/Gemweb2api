<#
.SYNOPSIS
  Streaming chat: the answer prints piece by piece as it arrives.

.EXAMPLE
  $env:GEMWEB2API_API_KEY = "the key from your config.json"
  .\examples\powershell_streaming.ps1 "Write a haiku about localhost"

.NOTES
  Invoke-RestMethod waits for the whole response, so streaming uses
  .NET's HttpWebRequest directly and reads the Server-Sent Events
  line by line. Works in Windows PowerShell 5.1 and PowerShell 7.
  Optional env: GEMWEB2API_BASE_URL, GEMWEB2API_MODEL.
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
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}

$text = ($Prompt -join " ").Trim()
if (-not $text) { $text = "Say hello in one short sentence." }
$BaseUrl = $BaseUrl.TrimEnd("/")

$messages = @()
if ($System) { $messages += @{ role = "system"; content = $System } }
$messages += @{ role = "user"; content = $text }
$body = @{ messages = $messages; stream = $true }
if ($Model) { $body["model"] = $Model }
$bytes = [System.Text.Encoding]::UTF8.GetBytes(($body | ConvertTo-Json -Depth 10))

$request = [System.Net.HttpWebRequest]::Create("$BaseUrl/chat/completions")
$request.Method = "POST"
$request.ContentType = "application/json; charset=utf-8"
$request.Accept = "text/event-stream"
$request.Timeout = $TimeoutSec * 1000
$request.ReadWriteTimeout = $TimeoutSec * 1000
if ($env:GEMWEB2API_API_KEY) {
    $request.Headers.Add("Authorization", "Bearer $($env:GEMWEB2API_API_KEY)")
}
$request.ContentLength = $bytes.Length
$stream = $request.GetRequestStream()
$stream.Write($bytes, 0, $bytes.Length)
$stream.Close()

try {
    $response = $request.GetResponse()
} catch [System.Net.WebException] {
    Write-Host "Streaming request to $BaseUrl failed." -ForegroundColor Red
    if ($_.Exception.Response) {
        $reader = New-Object System.IO.StreamReader($_.Exception.Response.GetResponseStream())
        Write-Host $reader.ReadToEnd()
        $reader.Close()
    } else {
        Write-Host $_.Exception.Message
        Write-Host "Is the server running (run.bat)? Try doctor.bat."
    }
    exit 1
}

$reader = New-Object System.IO.StreamReader(
    $response.GetResponseStream(), [System.Text.Encoding]::UTF8)
try {
    while ($null -ne ($line = $reader.ReadLine())) {
        $line = $line.Trim()
        if (-not $line.StartsWith("data:")) { continue }  # blanks, heartbeats
        $payload = $line.Substring(5).Trim()
        if ($payload -eq "[DONE]") { break }
        $chunk = $payload | ConvertFrom-Json
        if ($chunk.error) {
            Write-Host ""
            Write-Host "Gateway error: $($chunk.error | ConvertTo-Json -Compress)" -ForegroundColor Red
            exit 1
        }
        $piece = $chunk.choices[0].delta.content
        if ($piece) { Write-Host -NoNewline $piece }
    }
    Write-Host ""
} finally {
    $reader.Close()
    $response.Close()
}
