@echo off
REM =====================================================================
REM  Gemweb2api - one-time setup for Windows
REM
REM  What this does:
REM    1. Finds a working Python (python, then the py launcher) and
REM       checks it is 3.8 or newer. The whole project is Python
REM       standard library only, so there is nothing to pip install.
REM    2. Creates config.json from config.example.json ONLY if you do
REM       not already have one. An existing config.json is never touched.
REM    3. Creates the data\ folder if it is missing. Existing data is
REM       never touched.
REM    4. Runs the offline doctor checks if gemweb2api_cli.py is here.
REM
REM  No admin rights needed. Nothing is installed system-wide.
REM  Run "setup.bat --no-pause" to skip the pause at the end (scripts).
REM =====================================================================
setlocal
cd /d %~dp0

echo Gemweb2api setup
echo =================
echo.

REM --- 1. Find a Python that actually runs and is 3.8+ ----------------
REM We run it instead of just "where python", because Windows ships a
REM Microsoft Store stub named python.exe that is not a real Python.
set "PY="
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>&1
if not errorlevel 1 set "PY=python"
if not defined PY (
  py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>&1
  if not errorlevel 1 set "PY=py -3"
)

if not defined PY (
  echo [X] No working Python 3.8+ found.
  echo.
  echo     Install Python from https://www.python.org/downloads/
  echo     IMPORTANT: tick "Add python.exe to PATH" in the installer,
  echo     then run setup.bat again.
  echo.
  echo     If Python is installed but this still fails, open Windows
  echo     Settings ^> Apps ^> Advanced app settings ^> App execution
  echo     aliases and turn OFF the "python.exe" Store alias.
  goto :done_fail
)

for /f "delims=" %%V in ('%PY% -c "import sys; print(sys.version.split()[0])"') do set "PYVER=%%V"
echo [OK] Python %PYVER% found ^(%PY%^)
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if errorlevel 1 echo      Note: 3.8/3.9 work, but 3.10 or newer is recommended.

REM --- 2. config.json: create only if missing, never overwrite -------
if exist config.json (
  echo [OK] config.json already exists - left exactly as it is.
) else if exist config.example.json (
  copy config.example.json config.json >nul
  echo [OK] Created config.json from config.example.json.
  echo      It starts with a placeholder API key - change it in the
  echo      dashboard or in config.json before sharing the server.
) else (
  echo [!] No config.json and no config.example.json here.
  echo     The server will start with built-in defaults, but check you
  echo     unzipped / cloned the whole project folder.
)

REM --- 3. data folder ---------------------------------------------------
if exist data\ (
  echo [OK] data\ folder already exists - left exactly as it is.
) else (
  mkdir data
  echo [OK] Created data\ folder ^(accounts, keys and logs live here^).
)

REM --- 4. Offline doctor checks, with a plain fallback -----------------
echo.
if exist gemweb2api_cli.py (
  %PY% gemweb2api_cli.py doctor --offline --no-key-prompt
) else (
  echo Doctor not available ^(gemweb2api_cli.py missing^) - basic checks:
  if exist gemini_web2api_extended.py (echo   [OK] server file present) else (echo   [X] gemini_web2api_extended.py MISSING)
  if exist run.bat (echo   [OK] run.bat present) else (echo   [X] run.bat MISSING)
)

echo.
echo Next steps
echo ----------
echo   1. Start the server:      run.bat
echo      It prints your admin key the first time - keep that window open.
echo   2. Open the dashboard:    open-dashboard.bat
echo      Add your Gemini account there ^(extension import or cookies^).
echo   3. Try the web chat:      open-chat.bat
echo      Or chat in a terminal: chat.bat
echo   4. Something wrong?       doctor.bat
echo.
echo Your config.json and data\ are yours - setup, update and doctor
echo never overwrite or delete them. Back them up before big changes.
goto :done_ok

:done_fail
if /i not "%~1"=="--no-pause" pause
exit /b 1

:done_ok
if /i not "%~1"=="--no-pause" pause
exit /b 0
