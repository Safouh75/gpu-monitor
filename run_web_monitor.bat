@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3.10 or newer from python.org.
    pause
    exit /b 1
)

echo Checking tray icon libraries...
py -3 -m pip install --quiet --disable-pip-version-check -r requirements-web.txt
if errorlevel 1 (
    echo Could not install the tray libraries. Starting in console mode instead.
    py -3 gpu_monitor_web.py --console
    pause
    exit /b 0
)

start "" pyw -3 gpu_monitor_web.py
