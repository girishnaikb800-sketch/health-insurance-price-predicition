@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:5000
"C:\girishpython\python.exe" backend\app.py
pause
