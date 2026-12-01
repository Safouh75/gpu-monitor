# GPU Monitor

A lightweight desktop window that reads live NVIDIA GPU telemetry with `nvidia-smi`. It uses Python's built-in Tkinter GUI toolkit and has no third-party runtime dependencies.

## Run on Windows

1. Install the NVIDIA driver and Python 3.10 or newer. Make sure `nvidia-smi` works in Command Prompt.
2. Place `gpu_monitor.py` and `run_gpu_monitor.bat` in the same folder.
3. Double-click `run_gpu_monitor.bat`.

Alternatively, run `py -3 gpu_monitor.py` from that folder.

## Build a Windows executable

Run `build_windows_exe.bat` on a Windows PC with Python 3.10 or newer. The script installs PyInstaller and creates a standalone, windowed executable at `dist\GPU-Monitor.exe`. Copy that `.exe` to the target Windows PC; the target still needs the NVIDIA driver and `nvidia-smi`.

## Run on Linux or macOS

Run `python3 gpu_monitor.py` from a terminal. The machine needs an NVIDIA GPU and the NVIDIA driver utilities. Tkinter must be present in the Python installation.

## What it shows

- GPU temperature in °C
- Current board power draw in watts and the GPU's reported power limit
- VRAM allocation in use / total, shown in GB
- GPU processor utilization as a live percentage and graph
- A selectable 1, 2, or 5 second refresh interval

Each GPU has a live history chart beside its metric bars. The chart shows the last five minutes, with explicit units on each scale. Temperature uses 0–90 °C; power uses the GPU's reported maximum power limit, falling back to its reported power limit when necessary; VRAM uses the reported total memory converted to GB; GPU utilization always uses 0–100%. Faint horizontal lines mark quarter steps in each range, with unit-labeled tick values. Readings above a limit appear at the chart edge. History starts when the app opens and is cleared when it closes.

The app polls `nvidia-smi` directly. If the executable or GPU telemetry is unavailable, the window explains the issue and retries automatically.
