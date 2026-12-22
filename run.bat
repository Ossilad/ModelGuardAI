@echo off
REM ModelGuard AI - one-click start (Windows)
cd /d "%~dp0"
if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv
  .venv\Scripts\python -m pip install --upgrade pip -q
  .venv\Scripts\pip install -r requirements.txt
)
.venv\Scripts\python frontend\server.py
pause
