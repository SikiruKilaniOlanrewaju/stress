@echo off
setlocal
cd /d %~dp0
title Stress Detection Streamlit App
echo Starting Streamlit dashboard...
echo Open http://localhost:8501 when it is ready.
echo Press Ctrl+C in this window to stop the app.
echo.
start "" /b cmd /c "timeout /t 5 >nul && start http://localhost:8501"
py -3 -m streamlit run streamlit_app.py
pause
endlocal
