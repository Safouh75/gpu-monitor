# GPU Monitor

Live NVIDIA GPU telemetry from `nvidia-smi`, in two editions:

- **Desktop app** (`gpu_monitor.py`): a Tkinter window with no third-party dependencies.
- **Web app** (`gpu_monitor_web.py`): a dashboard in your browser, with a system-tray icon. You can also open it from your phone or laptop on the same network. It can also show the live inference speed (tokens per second) of a llama.cpp server.

Both use `gpu_telemetry.py` to read the GPU, so keep it in the same folder.

## Desktop app

### Run on Windows

1. Install the NVIDIA driver and Python 3.10 or newer. Make sure `nvidia-smi` works in Command Prompt.
2. Place `gpu_monitor.py`, `gpu_telemetry.py` and `run_gpu_monitor.bat` in the same folder.
3. Double-click `run_gpu_monitor.bat`.

Alternatively, run `py -3 gpu_monitor.py` from that folder.

### Build a Windows executable

Run `build_windows_exe.bat` on a Windows PC with Python 3.10 or newer. The script installs PyInstaller and creates a standalone, windowed executable at `dist\GPU-Monitor.exe`. Copy that `.exe` to the target Windows PC; the target still needs the NVIDIA driver and `nvidia-smi`.

### Run on Linux or macOS

Run `python3 gpu_monitor.py` from a terminal. The machine needs an NVIDIA GPU and the NVIDIA driver utilities. Tkinter must be present in the Python installation.

## Web app

![Web dashboard showing two GPUs (sample data)](docs/web-dashboard.png)

### Run on Windows

1. Install the NVIDIA driver and Python 3.10 or newer.
2. Keep `gpu_monitor_web.py`, `gpu_telemetry.py`, `llama_telemetry.py`, the `web` folder, `requirements-web.txt` and `run_web_monitor.bat` together.
3. Double-click `run_web_monitor.bat`. It installs the two tray libraries (`pystray`, `Pillow`) the first time, then opens the dashboard in your browser.

A GPU icon appears in the system tray, near the clock. Right-click it to:

- **Open dashboard**: this is also what double-clicking the icon does.
- **Allow phone / other devices**: lets devices on your network open the dashboard. Windows may ask once to allow it through the firewall. The app remembers this choice, so it stays on the next time you start it. The address to open on your phone appears in this menu and at the bottom of the dashboard, and **Copy network address** copies it.
- **Quit**: stops the app.

### llama.cpp inference speed

If you run models with llama.cpp's `llama-server`, the dashboard shows a **llama.cpp inference** panel at the top:

- **Live tokens/s** while a model is writing an answer, updated every second. If several requests run at once, the panel shows their combined speed.
- **The speed of the last answer** when the model is idle.
- A 15-minute speed chart, the model name, and whether the model is idle, reading a prompt or generating.

It works with a normal `llama-server` setup and needs no changes. GPU Monitor reads llama-server's `/slots` endpoint, which is on by default. For the most exact "last answer" figure, also start llama-server with `--metrics`. Without it, that figure is estimated from the live readings.

GPU Monitor looks for llama-server at `http://127.0.0.1:8080`, its default address. If yours uses another port or runs on another PC, start GPU Monitor once with, for example:

```
python gpu_monitor_web.py --llama-url http://127.0.0.1:8081
```

The address is remembered. If llama-server uses `--api-key`, pass the same key with `--llama-api-key KEY`, or set the `LLAMA_API_KEY` environment variable (the key is not saved). To hide the panel, use `--llama-url off`.

### Build a Windows executable

Run `build_web_exe.bat`. It creates `dist\GPU-Monitor-Web.exe`, a single file that includes the web page and the tray icon. The target PC still needs the NVIDIA driver.

### Options

```
python gpu_monitor_web.py [--lan | --local-only] [--port 8765] [--llama-url URL] [--llama-api-key KEY] [--no-browser] [--console]
```

- `--lan` / `--local-only`: turn network access on or off. Like the tray option, this choice is remembered. Without either flag, the app uses your last choice.
- `--llama-url`: the llama.cpp server to read tokens/s from (remembered), or `off`. `--llama-api-key` passes its API key.
- `--port`: the port to use (default 8765). If it is busy, the next free port is used.
- `--no-browser`: don't open the browser on start.
- `--console`: run without the tray icon. This is also used automatically if the tray libraries are missing.

Settings are stored in `%APPDATA%\GPU Monitor\settings.json` (on Linux, `~/.config/gpu-monitor/settings.json`).

The dashboard is served only from your PC. By default it is reachable only on that PC. With network access on, anyone on your network can view the readings, but they can't change anything.

## What it shows

- GPU temperature in °C
- Current board power draw in watts and the GPU's reported power limit
- VRAM allocation in use / total, shown in GB
- GPU processor utilization as a live percentage and graph
- A selectable 1, 2, or 5 second refresh interval

In both editions, each GPU has a live history chart beside its metric bars. The chart shows the last 15 minutes, with explicit units on each scale. The web app also marks every 5 minutes with a faint vertical line. Temperature uses 0–90 °C; power uses the GPU's reported maximum power limit, falling back to its reported power limit when necessary; VRAM uses the reported total memory converted to GB; GPU utilization always uses 0–100%. Faint horizontal lines mark quarter steps in each range, with unit-labeled tick values. Readings above a limit appear at the chart edge. History starts when the app opens and is cleared when it closes. The web app keeps history on the PC, so refreshing the page or opening it on another device shows the full 15 minutes.

The app polls `nvidia-smi` directly. If the executable or GPU telemetry is unavailable, the window explains the issue and retries automatically.
