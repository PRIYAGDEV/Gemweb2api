@echo off
REM =====================================================================
REM  Gemweb2api - open the dashboard in your default browser
REM
REM  Port, in order: an argument (open-dashboard.bat 9000), the
REM  GEMWEB2API_PORT environment variable, the "port" in config.json,
REM  else 8081. The server itself must already be running (run.bat) -
REM  this only opens the page. config.json is read for the port number
REM  only; no keys are read or shown.
REM =====================================================================
setlocal
cd /d %~dp0

set "PORT=%~1"
if not defined PORT set "PORT=%GEMWEB2API_PORT%"

if not defined PORT if exist config.json (
  for /f %%P in ('python -c "import json; print(int(json.load(open('config.json')).get('port', 8081)))" 2^>nul') do set "PORT=%%P"
)
if not defined PORT if exist config.json (
  for /f %%P in ('py -3 -c "import json; print(int(json.load(open('config.json')).get('port', 8081)))" 2^>nul') do set "PORT=%%P"
)
if not defined PORT set "PORT=8081"

echo Opening http://localhost:%PORT%/dashboard
echo (If the page does not load, start the server first with run.bat.)
start "" "http://localhost:%PORT%/dashboard"
exit /b 0
