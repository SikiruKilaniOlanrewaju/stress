@echo off
setlocal
for /f "tokens=2 delims=," %%a in ('tasklist /fi "imagename eq python.exe" /fo csv /nh ^| findstr /i "python.exe"') do (
  echo python process found: %%~a
)
echo If the app is still running, close the PowerShell window launched by start_server.bat or kill the python process from Task Manager.
endlocal
