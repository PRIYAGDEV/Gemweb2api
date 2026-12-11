@echo off
REM =====================================================================
REM  Gemweb2api - doctor: check the install and (if running) the server
REM
REM    doctor.bat              local checks + live server checks
REM    doctor.bat --offline    local checks only (server need not run)
REM
REM  Extra arguments are passed to:  gemweb2api_cli.py doctor
REM  It never prints your API keys, admin key, or cookies - only
REM  whether things exist and answer. Set GEMWEB2API_API_KEY (and
REM  optionally GEMWEB2API_ADMIN_KEY) in the environment to let the
REM  live checks sign in without being asked.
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
  echo [X] No working Python 3.8+ found. Run setup.bat - it explains
  echo     how to install Python and fix the Microsoft Store stub.
  if "%~1"=="" pause
  exit /b 1
)

if not exist gemweb2api_cli.py (
  echo [X] gemweb2api_cli.py is missing from this folder, so the doctor
  echo     cannot run. Re-download the project, keeping your config.json
  echo     and data\ folder.
  if "%~1"=="" pause
  exit /b 1
)

%PY% gemweb2api_cli.py doctor %*
set "CODE=%errorlevel%"
if "%~1"=="" pause
exit /b %CODE%
