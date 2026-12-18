@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" python -m venv .venv
if not exist "%PY%" goto fail
"%PY%" -m pip install -r requirements-ml.txt || goto fail
"%PY%" -m unittest discover -s tests -v || goto fail
if not exist data\generated\fields.npz (
  "%PY%" -m heat_diffusion.fields || goto fail
)
"%PY%" -m heat_diffusion.baselines || goto fail
"%PY%" -m heat_diffusion.train --track %* || goto fail
echo Training complete. Run start-lab.cmd to compare predictions.
pause
exit /b 0
:fail
echo Training stopped. Check the error above.
pause
exit /b 1
