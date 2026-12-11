@echo off
REM =====================================================================
REM  Gemweb2api - put a "Gemweb2api" shortcut on your Desktop
REM
REM  Uses PowerShell's built-in WScript.Shell COM object (part of
REM  Windows, nothing downloaded, no admin rights) to create:
REM    <your Desktop>\Gemweb2api.lnk   ->   run.bat in this folder
REM  Running it again simply rewrites that one shortcut, which is also
REM  the fix if you move this folder. Delete the shortcut any time.
REM
REM  Known limit: if this folder's path contains a single quote ('),
REM  the PowerShell line below will fail. In that case, right-click
REM  run.bat in Explorer and choose "Send to > Desktop" instead.
REM =====================================================================
setlocal
cd /d %~dp0

where powershell >nul 2>&1
if errorlevel 1 (
  echo [X] PowerShell was not found, so no shortcut was made.
  echo     By hand: right-click run.bat ^> Send to ^> Desktop.
  goto :done_fail
)

powershell -NoProfile -Command "$d=[Environment]::GetFolderPath('Desktop'); $s=(New-Object -ComObject WScript.Shell).CreateShortcut($d + '\Gemweb2api.lnk'); $s.TargetPath='%~dp0run.bat'; $s.WorkingDirectory='%~dp0'; $s.Description='Start the Gemweb2api server'; $s.Save(); Write-Host ('[OK] Shortcut created: ' + $d + '\Gemweb2api.lnk')"
if errorlevel 1 (
  echo [X] PowerShell reported an error - see above.
  echo     By hand: right-click run.bat ^> Send to ^> Desktop.
  goto :done_fail
)

echo Double-click it to start the server; the window must stay open
echo while the server runs.
goto :done_ok

:done_fail
if /i not "%~1"=="--no-pause" pause
exit /b 1

:done_ok
if /i not "%~1"=="--no-pause" pause
exit /b 0
