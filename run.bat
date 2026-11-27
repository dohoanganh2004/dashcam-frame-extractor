@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" extract_frames.py %*
) else (
    python extract_frames.py %*
)
if errorlevel 1 pause
