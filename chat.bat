@echo off
REM =====================================================================
REM  Gemweb2api - chat in this terminal (the server must be running)
REM
REM    chat.bat                          interactive chat
REM    chat.bat "your question"          one-shot answer
REM    chat.bat --model gemini-4-neon "hi"
REM    chat.bat --attach photo.png "what is this?"
REM
REM  All arguments go to gemweb2api_cli.py. Set GEMWEB2API_API_KEY in
REM  the environment, or the CLI asks for the key (hidden input, never
REM  saved). For the web chat page instead, use open-chat.bat.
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

if not exist gemweb2api_cli.py (
  echo [X] gemweb2api_cli.py is missing from this folder.
  pause
  exit /b 1
)

%PY% gemweb2api_cli.py chat %*
exit /b %errorlevel%
