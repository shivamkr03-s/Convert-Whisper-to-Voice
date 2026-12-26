@echo off
cd /d "%~dp0"
cd frontend
call npm.cmd run dev
pause
