@echo off
cd /d "%~dp0"
if not exist venv (
  py -3 -m venv venv || python -m venv venv
  venv\Scripts\python -m pip install --upgrade pip
  venv\Scripts\python -m pip install -r requirements.txt
)
if not exist suu\core\native\lzhuf.dll venv\Scripts\python scripts\build_native.py --quiet
start "" venv\Scripts\pythonw.exe main.py %*
