@echo off
cd /d "%~dp0"
if not exist frontend\dist\index.html (
 echo Run setup.bat first.
 pause
 exit /b 1
)
start "SwarAI" cmd.exe /k call start_backend.bat
timeout /t 4 /nobreak >nul
start "" http://127.0.0.1:8000
