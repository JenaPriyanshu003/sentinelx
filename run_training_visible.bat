@echo off
echo ========================================================
echo     SentinelX Automated Training - Overnight Monitor
echo ========================================================
echo.
echo Activating GPU Environment...
call venv_gpu\Scripts\activate.bat

echo Starting Pipeline...
python automate_pipeline.py

echo.
echo [!] Training script has stopped/finished.
pause
