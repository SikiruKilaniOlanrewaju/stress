@echo off
setlocal
cd /d %~dp0
title Stress Detection System
echo Starting Stress Detection System...
echo Open http://127.0.0.1:8000/ui after the server starts.
echo Press Ctrl+C in this window to stop the server.
echo.
py -3 -m uvicorn main:app --host 127.0.0.1 --port 8000 1>> server.out.log 2>> server.err.log
echo.
echo The server stopped. Check server.err.log if anything failed.
pause
endlocal
