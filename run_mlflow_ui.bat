@echo off
REM Opens the MLflow experiment dashboard. Then open http://localhost:5000
cd /d "%~dp0"
call _py.bat || exit /b 1
"%PY%" -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
pause
