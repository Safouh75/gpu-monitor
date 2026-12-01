@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if errorlevel 1 (
    echo Python was not found. Install Python 3.10 or newer from python.org.
    pause
    exit /b 1
)

py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
    echo Python 3.10 or newer is required to build GPU Monitor.
    pause
    exit /b 1
)

echo Installing the PyInstaller build tool...
py -3 -m pip install --upgrade pyinstaller
if errorlevel 1 (
    echo Could not install PyInstaller. Check your internet connection and try again.
    pause
    exit /b 1
)

echo Building GPU-Monitor.exe...
py -3 -m PyInstaller --noconfirm --clean --onefile --windowed --name GPU-Monitor gpu_monitor.py
if errorlevel 1 (
    echo Build failed. Review the error above.
    pause
    exit /b 1
)

echo.
echo Build complete: %~dp0dist\GPU-Monitor.exe
echo Copy GPU-Monitor.exe to a Windows computer with an NVIDIA driver installed.
pause
