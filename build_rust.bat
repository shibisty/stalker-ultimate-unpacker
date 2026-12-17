@echo off
rem Builds the Rust module again (after changes in native_rs\src). Close the program first: Windows keeps a loaded .pyd locked.
cd /d "%~dp0"
if exist venv\Scripts\python.exe (venv\Scripts\python scripts\build_rust.py %*) else (py -3 scripts\build_rust.py %*)
pause
