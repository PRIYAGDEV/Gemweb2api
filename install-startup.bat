@echo off
REM =====================================================================
REM  Gemweb2api - start automatically when YOU sign in to Windows
REM
REM  Exactly what this does, nothing more:
REM    Creates one small file in your own Startup folder:
REM      %APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\Gemweb2api.bat
REM    That file changes into this project folder and starts run.bat
REM    in a minimized window. Windows runs everything in that folder
REM    at sign-in - that is the whole mechanism.
REM
REM  - No admin rights, no service, no registry, no scheduled task.
REM  - Only your Windows user is affected.
REM  - Undo any time with uninstall-startup.bat, or just delete that
REM    one file. You can open it in Notepad first to see all 4 lines.
REM  - If you MOVE this project folder later, run this again with
REM    --force so the path is rewritten.
REM
REM  Note: the server window stays open (minimized) while it runs.
REM  Closing that window stops the server until next sign-in.
REM =====================================================================
setlocal
cd /d %~dp0

set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
set "TARGET=%STARTUP%\Gemweb2api.bat"

if exist "%TARGET%" if /i not "%~1"=="--force" (
  echo Already installed:
  echo   %TARGET%
  echo.
  echo Nothing changed. Run "install-startup.bat --force" to rewrite it
  echo ^(for example after moving this folder^), or uninstall-startup.bat
  echo to remove it.
  goto :done_ok
)

if not exist "%STARTUP%\" mkdir "%STARTUP%"

> "%TARGET%" echo @echo off
>>"%TARGET%" echo REM Gemweb2api - start at sign-in. Created by install-startup.bat.
>>"%TARGET%" echo REM Delete this file (or run uninstall-startup.bat) to stop auto-start.
>>"%TARGET%" echo cd /d "%~dp0"
>>"%TARGET%" echo start "Gemweb2api" /min cmd /c run.bat

if not exist "%TARGET%" (
  echo [X] Could not write %TARGET%
  goto :done_fail
)

echo [OK] Auto-start installed. The file created is:
echo        %TARGET%
echo      and it contains exactly this:
echo.
type "%TARGET%"
echo.
echo Gemweb2api will start minimized next time you sign in.
echo To undo: uninstall-startup.bat
goto :done_ok

:done_fail
if /i not "%~1"=="--no-pause" if /i not "%~2"=="--no-pause" pause
exit /b 1

:done_ok
if /i not "%~1"=="--no-pause" if /i not "%~2"=="--no-pause" pause
exit /b 0
