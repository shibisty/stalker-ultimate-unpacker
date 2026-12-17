@echo off
cd /d "%~dp0"
if not exist venv (
  py -3 -m venv venv || python -m venv venv
  venv\Scripts\python -m pip install --upgrade pip
  venv\Scripts\python -m pip install -r requirements.txt
)
set NEED_NATIVE=
if not exist suu\core\native\lzhuf.dll set NEED_NATIVE=1
if not exist suu\core\native\bcn.dll set NEED_NATIVE=1
if not exist suu\core\native\geo.dll set NEED_NATIVE=1
if defined NEED_NATIVE venv\Scripts\python scripts\build_native.py --quiet
rem the Rust module (native_rs): built once when cargo is there; build_rust.bat builds it again after changes
if not exist suu\core\native\suu_native.pyd venv\Scripts\python scripts\build_rust.py
start "" venv\Scripts\pythonw.exe main.py %*
