@echo off
REM =====================================================================
REM  Gemweb2api - redact a Gemini protocol capture (tools\capture_protocol.py)
REM
REM    capture-protocol.bat capture.har
REM    capture-protocol.bat payload.txt --out redacted.json
REM
REM  You can also drag a .har or payload .txt file onto this script.
REM  It prints only payload slot numbers/enums: your prompt, cookies,
REM  tokens, account and conversation ids are redacted. Read the
REM  output once before sharing it. See README: If generation breaks.
REM =====================================================================
setlocal
cd /d %~dp0

set "PY="
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>&1
if not errorlevel 1 set "PY=python"
if not defined PY (
  py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>&1
  if not errorlevel 1 set "PY=py -3"
)
if not defined PY (
  echo [X] No working Python 3.8+ found. Run setup.bat first.
  pause
  exit /b 1
)
if "%~1"=="" (
  echo Usage: capture-protocol.bat capture.har
  echo        capture-protocol.bat payload.txt --out redacted.json
  echo Or drag a .har / payload .txt file onto this script.
  pause
  exit /b 2
)
%PY% tools\capture_protocol.py %*
set "CODE=%errorlevel%"
pause
exit /b %CODE%
