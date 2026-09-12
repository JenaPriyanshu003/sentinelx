@echo off
setlocal enabledelayedexpansion

echo =======================================================
echo SentinelX Neural Suite - System Launcher
echo =======================================================

echo.
echo [*] Detecting Python installation...
set PYTHON_CMD=

REM Check py launcher
py -3.12 --version >nul 2>&1
if !errorlevel! equ 0 (
    set PYTHON_CMD=py -3.12
    goto :FoundPython
)

py --version >nul 2>&1
if !errorlevel! equ 0 (
    set PYTHON_CMD=py
    goto :FoundPython
)

REM Check standard python
python --version >nul 2>&1
if !errorlevel! equ 0 (
    set PYTHON_CMD=python
    goto :FoundPython
)

REM Check common installation paths
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "PYTHON_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    goto :FoundPython
)
if exist "C:\Program Files\Python312\python.exe" (
    set "PYTHON_CMD=C:\Program Files\Python312\python.exe"
    goto :FoundPython
)

echo [!] Python 3.12+ was not detected in PATH.
echo [!] Please install Python from https://www.python.org/downloads/
pause
exit /b 1

:FoundPython
echo [*] Using Python: %PYTHON_CMD%

set VENV_DIR=venv_gpu
if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [*] Creating virtual environment %VENV_DIR%...
    "%PYTHON_CMD%" -m venv %VENV_DIR%
) else (
    "%VENV_DIR%\Scripts\python.exe" --version >nul 2>&1
    if errorlevel 1 (
        echo [*] Refreshing virtual environment...
        rmdir /s /q %VENV_DIR%
        "%PYTHON_CMD%" -m venv %VENV_DIR%
    )
)

echo [*] Activating virtual environment...
call %VENV_DIR%\Scripts\activate.bat

echo [*] Verifying backend dependencies...
python -m pip install -q -r requirements.txt

echo.
echo [*] Checking frontend dependencies...
cd frontend
if not exist node_modules (
    echo [*] Installing frontend npm packages...
    call npm install
)
cd ..

echo.
echo =======================================================
echo Launching SentinelX Servers...
echo =======================================================

echo Starting Backend on http://127.0.0.1:8000
start "SentinelX Backend" cmd /k "call %VENV_DIR%\Scripts\activate.bat && python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload"

echo Starting Frontend on http://127.0.0.1:5173
cd frontend
start "SentinelX Frontend" cmd /k "npm run dev"
cd ..

echo.
echo [*] Both servers are starting up in separate terminal windows!
echo [*] Dashboard: http://127.0.0.1:5173
echo [*] API Documentation: http://127.0.0.1:8000/docs
echo.
