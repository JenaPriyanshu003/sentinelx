@echo off
setlocal enabledelayedexpansion

echo =======================================================
echo SentinelX Neural Engine - Extension Background Service
echo =======================================================

set PYTHON_CMD=
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "PYTHON_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
) else (
    set "PYTHON_CMD=python"
)

set VENV_DIR=venv_gpu
if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [*] Setting up virtual environment...
    "%PYTHON_CMD%" -m venv %VENV_DIR%
)

call "%VENV_DIR%\Scripts\activate.bat"
echo [*] SentinelX Neural Engine is online and ready for your Chrome Extension.
echo [*] You can minimize this window.
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
