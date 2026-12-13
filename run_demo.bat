@echo off
REM Starts the Project 20 demo. Wait for "Application startup complete" (about 1 minute), then open http://localhost:8000
cd /d "%~dp0"
call _py.bat || exit /b 1
"%PY%" -m uvicorn app.main:app --port 8000
pause
