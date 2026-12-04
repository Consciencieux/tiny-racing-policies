@echo off
cd /d "%~dp0"
if "%~1"=="" goto choose
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0train.ps1" %*
goto done
:choose
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0train.ps1" -ChooseInputMode
:done
set "result=%ERRORLEVEL%"
echo.
echo Exit code: %result%
pause
exit /b %result%
