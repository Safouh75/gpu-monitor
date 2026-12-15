@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3.10 or newer from python.org.
    pause
    exit /b 1
)

echo Checking helper libraries (tray icon, system stats)...
py -3 -m pip install --quiet --disable-pip-version-check -r requirements-web.txt
if errorlevel 1 (
    echo Could not install the helper libraries. Starting in console mode instead.
    py -3 gpu_monitor_web.py --console
    pause
    exit /b 0
)

start "" pyw -3 gpu_monitor_web.py
