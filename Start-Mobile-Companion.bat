@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run Setup-Research-Pilot.bat first.
 exit /b 1
)
echo Start the local GPU workspace first. This server binds to loopback only.
".venv\Scripts\python.exe" -m backend.mobile_companion
