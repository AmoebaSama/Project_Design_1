@echo off
REM =====================================================
REM Soldering Defect Detection - Quick Start Script
REM Windows Batch File
REM =====================================================

setlocal enabledelayedexpansion

echo.
echo =============================================
echo  SOLDERING DEFECT DETECTION SETUP
echo =============================================
echo.

REM Check Python
echo Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)
python --version
echo.

REM Run Python quickstart
echo Running setup checks...
python quickstart.py

if errorlevel 1 (
    echo.
    echo Setup failed. Please see errors above.
    pause
    exit /b 1
)

echo.
echo =============================================
echo  READY TO RUN TRAINING!
echo =============================================
echo.
echo Option 1: Run complete pipeline
echo   python main.py --step all
echo.
echo Option 2: Prepare data only
echo   python src/data_preparation.py
echo.
echo Option 3: Train model only
echo   python src/train.py
echo.
echo Option 4: Run inference only
echo   python src/inference.py
echo.
pause
