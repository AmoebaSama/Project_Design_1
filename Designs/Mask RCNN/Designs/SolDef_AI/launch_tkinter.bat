@echo off
REM =====================================================
REM PCB Defect Detector - Tkinter Desktop App Launcher
REM Windows Batch File
REM =====================================================

echo.
echo =====================================================
echo  PCB DEFECT DETECTOR - DESKTOP APP
echo =====================================================
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Run tkinter app
echo Starting desktop application...
echo.

python app_tkinter.py

pause
