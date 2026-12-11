@echo off
REM =====================================================================
REM  Gemweb2api - stop starting automatically at sign-in
REM
REM  Deletes exactly one file, the one install-startup.bat created:
REM    %APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\Gemweb2api.bat
REM  Nothing else is touched - not the project, not config.json, not
REM  data\, and a server that is running right now keeps running.
REM =====================================================================
setlocal

set "TARGET=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\Gemweb2api.bat"

if not exist "%TARGET%" (
  echo Auto-start is not installed ^(no Gemweb2api.bat in your Startup
  echo folder^), so there is nothing to remove.
  goto :done_ok
)

echo Removing:
echo   %TARGET%
del "%TARGET%"

if exist "%TARGET%" (
  echo [X] The file is still there - something may have it open.
  echo     You can delete it by hand in Explorer; the path is above.
  goto :done_fail
)

echo [OK] Auto-start removed. Start the server by hand with run.bat
echo      whenever you want it.
goto :done_ok

:done_fail
if /i not "%~1"=="--no-pause" pause
exit /b 1

:done_ok
if /i not "%~1"=="--no-pause" pause
exit /b 0
