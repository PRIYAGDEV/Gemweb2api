<#
.SYNOPSIS
  List the models your Gemweb2api gateway offers.

.EXAMPLE
  $env:GEMWEB2API_API_KEY = "the key from your config.json"
  .\examples\powershell_models.ps1

.NOTES
  Windows PowerShell 5.1 and PowerShell 7 both work. If Windows
  refuses to run the script, allow local scripts once with:
      Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
  Optional env: GEMWEB2API_BASE_URL (default http://localhost:8081/v1).
  The key comes from the environment - never paste a real key into a
  script you might share.
#>
[CmdletBinding()]
param(
    [string]$BaseUrl = $(if ($env:GEMWEB2API_BASE_URL) { $env:GEMWEB2API_BASE_URL } else { "http://localhost:8081/v1" })
)

$ErrorActionPreference = "Stop"
$BaseUrl = $BaseUrl.TrimEnd("/")
$headers = @{}
if ($env:GEMWEB2API_API_KEY) {
    $headers["Authorization"] = "Bearer $($env:GEMWEB2API_API_KEY)"
}

try {
    $result = Invoke-RestMethod -Method Get -Uri "$BaseUrl/models" -Headers $headers -TimeoutSec 30
} catch {
    Write-Host "Could not list models from $BaseUrl" -ForegroundColor Red
    Write-Host $_.Exception.Message
    Write-Host "Is the server running (run.bat)? Is GEMWEB2API_API_KEY set to the key in config.json?"
    exit 1
}

$result.data | ForEach-Object {
    $desc = ""
    if ($_.description) { $desc = $_.description }
    elseif ($_.desc)    { $desc = $_.desc }
    "{0,-28} {1}" -f $_.id, $desc
}
