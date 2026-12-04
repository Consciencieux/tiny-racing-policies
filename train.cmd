@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1

where uv >nul 2>nul
if not errorlevel 1 (
    if "%~1"=="" (
        uv run python -m peak_racing start --choose
    ) else (
        uv run python -m peak_racing start %*
    )
    goto finish
)

if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
    goto runpy
)
where py >nul 2>nul
if not errorlevel 1 (
    set "PY=py -3"
    goto runpy
)
where python >nul 2>nul
if not errorlevel 1 (
    set "PY=python"
    goto runpy
)

echo 找不到 uv，也找不到 Python 3.12。
echo 推荐安装 uv：https://docs.astral.sh/uv/getting-started/installation/
echo 或者：
echo   py -3 -m venv .venv
echo   .venv\Scripts\python -m pip install -r requirements.txt
goto failed

:runpy
%PY% -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>nul
if errorlevel 1 (
    echo 需要 Python 3.12 或 3.13。当前解释器：
    %PY% --version
    goto failed
)
%PY% -c "import torch, stable_baselines3" >nul 2>nul
if errorlevel 1 (
    echo 这个 Python 还没有训练依赖。在仓库根目录执行：
    echo   %PY% -m venv .venv
    echo   .venv\Scripts\python -m pip install -r requirements.txt
    goto failed
)
if "%~1"=="" (
    %PY% -m peak_racing start --choose
) else (
    %PY% -m peak_racing start %*
)
goto finish

:failed
if "%~1"=="" pause
exit /b 1

:finish
set "result=%ERRORLEVEL%"
if not "%result%"=="0" echo Exit code: %result%
if "%~1"=="" pause
exit /b %result%
