@echo off
REM Launch gemini-web2api extended on Windows. Stdlib only - no pip install needed.
setlocal
cd /d %~dp0

if not exist config.json (
  if exist config.example.json (
    copy /y config.example.json config.json >nul
    echo Created config.json from config.example.json - edit it to add your cookie file / API keys.
  )
)

where python >nul 2>&1
if %errorlevel% equ 0 (
  python gemini_web2api_extended.py %*
  exit /b %errorlevel%
)

where py >nul 2>&1
if %errorlevel% equ 0 (
  py gemini_web2api_extended.py %*
  exit /b %errorlevel%
)

echo Python 3.8+ is required. Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH", then run run.bat again.
exit /b 1
