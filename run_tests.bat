@echo off
REM Runs the unit tests and the CI quality gate.
cd /d "%~dp0"
call _py.bat || exit /b 1
"%PY%" -m pytest -q tests
"%PY%" src\quality_gate.py
pause
