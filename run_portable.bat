@echo off
setlocal enabledelayedexpansion

cd /d %~dp0
title Stress Detection System Portable Launcher

echo ============================================
echo   Stress Detection System - Portable Launch
echo ============================================
echo.

set "PYTHON=py -3"
set "VENV=.venv"
set "ACTIVATE=%VENV%\Scripts\activate.bat"
set "PORT=8000"

if not exist "%VENV%" (
    echo Creating virtual environment...
    %PYTHON% -m venv "%VENV%"
    if errorlevel 1 (
        echo Failed to create virtual environment.
        pause
        exit /b 1
    )
)

if not exist "%ACTIVATE%" (
    echo Virtual environment activation script not found.
    pause
    exit /b 1
)

call "%ACTIVATE%"

echo Upgrading pip...
python -m pip install --upgrade pip >nul 2>&1

echo Installing project dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed.
    pause
    exit /b 1
)

if not exist "dataset\raw" mkdir dataset\raw
if not exist "dataset\processed" mkdir dataset\processed
if not exist "models\trained_models" mkdir models\trained_models
if not exist "dataset\processed\exports" mkdir dataset\processed\exports

echo.
echo Starting server on http://127.0.0.1:%PORT%/ui
echo Leave this window open while using the app.
echo.

start "" /b cmd /c "timeout /t 5 >nul && start http://127.0.0.1:%PORT%/ui"
uvicorn main:app --host 127.0.0.1 --port %PORT%

echo.
echo The server has stopped.
pause
endlocal
