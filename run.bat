@echo off
REM Launch Gemweb2api on Windows. Stdlib only - no pip install needed.
REM Arguments are passed through, e.g. run.bat --port 9000
setlocal
cd /d %~dp0

if not exist config.json (
  if exist config.example.json (
    copy /y config.example.json config.json >nul
    echo Created config.json from config.example.json - the startup banner prints your admin key.
  )
)

REM Actually RUN each candidate: "where python" also finds the Microsoft
REM Store stub named python.exe, which is not a real Python.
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
  pause
  exit /b 1
)
%PY% gemini_web2api_extended.py %*
exit /b %errorlevel%
