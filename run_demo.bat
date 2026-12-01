@echo off
REM One-click demo for Windows: double-click this file.
REM First run only: creates .venv-demo and installs requirements-demo.txt (PyTorch CPU included; a few minutes).
REM Needs Python 3.10+ (64-bit) from python.org. Options are passed on, e.g.  run_demo.bat rally --viewer
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 'Python 3.10 or newer is required')" || goto :fail
if not exist .venv-demo\.installed (
  echo First run: setting up .venv-demo ^(a few minutes^)...
  %PY% -m venv .venv-demo || goto :fail
  .venv-demo\Scripts\python -m pip install --upgrade pip || goto :fail
  .venv-demo\Scripts\python -m pip install -r requirements-demo.txt || goto :fail
  type nul > .venv-demo\.installed
)
.venv-demo\Scripts\python run_demo.py %*
pause
exit /b 0

:fail
echo Setup failed. Install Python 3.10+ (64-bit) from https://www.python.org and run this file again.
pause
exit /b 1
