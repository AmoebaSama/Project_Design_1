@echo off
REM =====================================================
REM PCB Defect Detector - Streamlit Web App Launcher
REM Windows Batch File
REM =====================================================

echo.
echo =====================================================
echo  PCB DEFECT DETECTOR - STREAMLIT WEB APP
echo =====================================================
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Run streamlit
echo Starting Streamlit app...
echo Opening http://localhost:8501 in your browser...
echo.

python -m streamlit run app_streamlit.py

pause
