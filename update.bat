@echo off
REM =====================================================================
REM  Gemweb2api - safe update for Windows
REM
REM  Git installs: shows the status, REFUSES to continue if you have
REM  uncommitted changes to tracked files, then does a fast-forward
REM  only pull. It never resets, cleans, stashes, or force-anything,
REM  so it cannot throw your work away.
REM
REM  config.json and data\ are not touched by this script. (If you
REM  committed config.json yourself, git treats it like any tracked
REM  file - the dirty check below protects you either way.)
REM
REM  Zip installs: explains how to update by hand without losing your
REM  config or accounts.
REM
REM  Tip: stop the server (Ctrl+C in its window) before updating, then
REM  start it again with run.bat.
REM =====================================================================
setlocal
cd /d %~dp0

echo Gemweb2api update
echo ==================
echo.

if not exist .git\ goto :zip_install

where git >nul 2>&1
if errorlevel 1 (
  echo [X] This is a git folder, but git is not on your PATH.
  echo     Install Git for Windows from https://git-scm.com/ and retry,
  echo     or update from a zip as described below.
  echo.
  goto :zip_install
)

echo Current status:
git status --short --branch
echo.

REM --- Refuse on dirty tracked changes (unstaged or staged) ------------
git diff --quiet
if errorlevel 1 goto :dirty
git diff --cached --quiet
if errorlevel 1 goto :dirty

echo No uncommitted changes to tracked files. Pulling (fast-forward only)...
echo.
git pull --ff-only
if errorlevel 1 (
  echo.
  echo [X] The pull did not go through. Common reasons:
  echo     - No internet, or the remote needs you to sign in.
  echo     - Your branch and the remote have both moved ^(diverged^).
  echo       This script will not merge or rewrite anything for you.
  echo       Look at "git log --oneline -5" and "git status", and merge
  echo       or rebase by hand when you are ready. Nothing was changed
  echo       by this script beyond what git itself reported above.
  goto :done_fail
)

echo.
echo [OK] Updated. config.json and data\ were not touched.
echo      Restart the server with run.bat to use the new code.
echo      If setup steps changed, setup.bat is safe to run again.
goto :done_ok

:dirty
echo [X] You have uncommitted changes to tracked files (see status above),
echo     so this script stops here instead of risking them.
echo.
echo     Your options:
echo       - Keep them:   git add -A ^&^& git commit -m "my changes"
echo       - Park them:   git stash   (bring back later with: git stash pop)
echo       - See them:    git diff
echo     Then run update.bat again.
echo.
echo     Nothing was changed. config.json and data\ are untouched.
goto :done_fail

:zip_install
echo This folder is not a git clone, so there is nothing to pull.
echo To update a zip install without losing your setup:
echo.
echo   1. Stop the server (Ctrl+C in its window).
echo   2. Download the new zip and unzip it into a NEW folder first.
echo   3. Copy these from this old folder into the new one:
echo        config.json
echo        data\          (the whole folder - accounts, keys, logs)
echo      Also copy any skills\ folders you added yourself.
echo   4. Run setup.bat in the new folder (it keeps your config), then
echo      run.bat. Keep the old folder until the new one works.
echo.
echo Never unzip a new release straight over this folder without a
echo backup of config.json and data\ first.
goto :done_ok

:done_fail
if /i not "%~1"=="--no-pause" pause
exit /b 1

:done_ok
if /i not "%~1"=="--no-pause" pause
exit /b 0
