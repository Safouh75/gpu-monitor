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
    echo Python 3.10 or newer is required to build GPU Monitor Web.
    pause
    exit /b 1
)

echo Installing PyInstaller and the tray icon libraries...
py -3 -m pip install --upgrade pyinstaller -r requirements-web.txt
if errorlevel 1 (
    echo Could not install the build tools. Check your internet connection and try again.
    pause
    exit /b 1
)

echo Building GPU-Monitor-Web.exe...
py -3 -m PyInstaller --noconfirm --clean --onefile --windowed --name GPU-Monitor-Web --add-data "web\index.html;web" --hidden-import pystray._win32 gpu_monitor_web.py
if errorlevel 1 (
    echo Build failed. Review the error above.
    pause
    exit /b 1
)

echo.
echo Build complete: %~dp0dist\GPU-Monitor-Web.exe
echo Double-click it to start. Look for the GPU icon in the system tray, near the clock.
pause
