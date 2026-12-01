@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3.10 or newer from python.org.
    pause
    exit /b 1
)

start "" pyw -3 gpu_monitor.py
if errorlevel 1 (
    py -3 gpu_monitor.py
    pause
)
