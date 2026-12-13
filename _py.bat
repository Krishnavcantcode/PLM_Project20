@echo off
REM Finds a Python: Anaconda first (best package support), else the one on PATH.
set "PY="
if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if not defined PY (where python >nul 2>nul && set "PY=python")
if not defined PY (echo Python not found. Install Python 3.10+ and try again. & pause & exit /b 1)
