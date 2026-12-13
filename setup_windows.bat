@echo off
REM One-time setup: installs what the demo needs, in small steps with retries (slow internet safe).
cd /d "%~dp0"
echo started %date% %time% > setup_log.txt
call _py.bat
echo PY=%PY% >> setup_log.txt
echo Using Python: %PY%
"%PY%" --version
set PIPX=-m pip install --timeout 120 --retries 10 --prefer-binary
echo.
echo ===== Step 1/3: web API (small) =====
"%PY%" %PIPX% fastapi uvicorn pydantic httpx
echo.
echo ===== Step 2/3: model library =====
"%PY%" %PIPX% lightgbm joblib pytest
echo.
echo ===== Step 3/3 (optional, only for the MLflow dashboard) =====
"%PY%" %PIPX% mlflow
echo.
echo ===== Checking the install =====
"%PY%" -c "import fastapi, uvicorn, pydantic, lightgbm, joblib, pandas, numpy; print('DEMO PACKAGES OK')"
"%PY%" -c "import mlflow; print('MLFLOW OK')"
echo Setup finished. You can close this window.
pause
