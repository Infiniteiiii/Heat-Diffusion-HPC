@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "LAB_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%LAB_PYTHON%" set "LAB_PYTHON=%LocalAppData%\Python\bin\python.exe"
if not exist "%LAB_PYTHON%" set "LAB_PYTHON=python"
"%LAB_PYTHON%" -m heat_diffusion.web --port 8769
if errorlevel 1 (
    echo Thermal Lab could not start. Check the error above.
    pause
    exit /b 1
)
