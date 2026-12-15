#!/usr/bin/env python3
"""GPU Monitor, web edition.

Runs a small local web server that polls nvidia-smi and serves a live dashboard
in your browser. A system-tray icon lets you open the dashboard, allow other
devices on your network to view it (remembered between runs), or quit. If the tray libraries (pystray and
Pillow) are not installed, it runs in a console window instead.

Usage:
    python gpu_monitor_web.py               # uses your last choice (this PC only at first)
    python gpu_monitor_web.py --lan         # also viewable from your phone or laptop
    python gpu_monitor_web.py --local-only  # back to this PC only
    python gpu_monitor_web.py --port 9000 --no-browser
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from gpu_telemetry import find_nvidia_smi, read_gpus
from llama_telemetry import DEFAULT_URL as DEFAULT_LLAMA_URL, LlamaTelemetry
from system_telemetry import SystemTelemetry


APP_NAME = "GPU Monitor"
DEFAULT_PORT = 8765
PORT_ATTEMPTS = 20
SAMPLE_SECONDS = 1.0
HISTORY_SECONDS = 15 * 60


def resource_path(name: str) -> Path:
    """Locate a bundled file both from source and inside a PyInstaller .exe."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / name


def settings_path() -> Path:
    """Where the app keeps its settings (%APPDATA%\\GPU Monitor on Windows)."""
    if os.name == "nt" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "GPU Monitor" / "settings.json"
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "gpu-monitor" / "settings.json"


def load_settings() -> dict[str, object]:
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(**changes: object) -> None:
    settings = load_settings()
    settings.update(changes)
    path = settings_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    except OSError:
        pass  # settings are a convenience; the app still works without them


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on local networks, most likely first."""
    found: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))  # no packets are sent
            found.append(probe.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(str(info[4][0]))
    except OSError:
        pass

    def usable(address: str) -> bool:
        return not address.startswith(("127.", "169.254.", "0."))

    def rank(address: str) -> int:
        # Home routers almost always hand out 192.168.x.x; 172.x is often a
        # virtual adapter (Hyper-V, WSL, Docker), so it goes last.
        return 0 if address.startswith("192.168.") else 1 if address.startswith("10.") else 2

    unique = list(dict.fromkeys(a for a in found if usable(a)))
    return sorted(unique, key=rank)


def compact(value: float | None, digits: int) -> float | int | None:
    """Round a reading for the chart so the history stays small to send."""
    if value is None:
        return None
    return round(value) if digits == 0 else round(value, digits)


class Telemetry:
    """Polls nvidia-smi in the background and keeps 15 minutes of history."""

    def __init__(self) -> None:
        self.executable = find_nvidia_smi()
        self.lock = threading.Lock()
        self.gpus: list[dict[str, object]] = []
        self.error: str | None = "Looking for NVIDIA GPU…"
        self.updated: float | None = None
        self.histories: dict[str, deque[tuple]] = {}
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="telemetry", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def _run(self) -> None:
        while not self.stop_event.is_set():
            started = time.monotonic()
            self.sample()
            self.stop_event.wait(max(0.1, SAMPLE_SECONDS - (time.monotonic() - started)))

    def sample(self) -> None:
        if self.executable is None:
            self.executable = find_nvidia_smi()
        gpus: list[dict[str, object]] = []
        error = None
        if self.executable is None:
            error = ("nvidia-smi was not found. Install the NVIDIA driver and run this app "
                     "on a computer with an NVIDIA GPU.")
        else:
            try:
                gpus = read_gpus(self.executable)
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                error = str(exc)
        now = time.monotonic()
        readings = {str(gpu["index"]): gpu for gpu in gpus}
        with self.lock:
            self.gpus = gpus
            self.error = error
            if not error:
                self.updated = time.time()
            for index in readings:
                self.histories.setdefault(index, deque())
            for index, history in self.histories.items():
                gpu = readings.get(index, {})
                used = gpu.get("memory_used")
                history.append((now, gpu.get("temperature"), gpu.get("power"),
                                float(used) / 1024 if used is not None else None,
                                gpu.get("utilization")))
                while history and history[0][0] < now - HISTORY_SECONDS:
                    history.popleft()

    def snapshot(self) -> dict[str, object]:
        now = time.monotonic()
        with self.lock:
            history = {
                index: [[round(now - t, 1), compact(temp, 0), compact(power, 1),
                         compact(mem, 2), compact(util, 0)]
                        for t, temp, power, mem, util in samples]
                for index, samples in self.histories.items()
            }
            return {
                "ok": self.error is None,
                "error": self.error,
                "updated": self.updated,
                "gpus": self.gpus,
                "history": history,
                "historySeconds": HISTORY_SECONDS,
            }


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "GPUMonitor/1.0"
    telemetry: Telemetry
    llama: LlamaTelemetry | None = None
    system: SystemTelemetry | None = None
    page: bytes
    access_info = staticmethod(lambda: {})

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", self.page)
        elif path == "/api/state":
            state = self.telemetry.snapshot()
            state["access"] = self.access_info()
            state["system"] = self.system.snapshot() if self.system is not None else None
            state["llama"] = (self.llama.snapshot()
                              if self.llama is not None and not self.llama.disabled else None)
            body = json.dumps(state, separators=(",", ":")).encode()
            self._send(200, "application/json", body, compress=True)
        elif path == "/favicon.ico":
            self._send(204, "text/plain", b"")
        else:
            self._send(404, "text/plain; charset=utf-8", b"Not found")

    def _send(self, status: int, content_type: str, body: bytes, compress: bool = False) -> None:
        gzipped = compress and "gzip" in self.headers.get("Accept-Encoding", "")
        if gzipped:
            body = gzip.compress(body, compresslevel=5)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if gzipped:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        # Stay quiet; a windowed .exe has no console to write to.
        pass


class WebServer:
    """Runs the HTTP server on a background thread and can rebind it."""

    def __init__(self, telemetry: Telemetry, port: int, lan: bool,
                 llama: LlamaTelemetry | None = None,
                 system: SystemTelemetry | None = None) -> None:
        handler = type("Handler", (DashboardHandler,), {
            "telemetry": telemetry,
            "llama": llama,
            "system": system,
            "page": resource_path("web/index.html").read_bytes(),
            "access_info": staticmethod(self.access_info),
        })
        self.handler = handler
        self.preferred_port = port
        self.lan = lan
        self.httpd: ThreadingHTTPServer | None = None
        self.port = port

    def start(self) -> None:
        host = "0.0.0.0" if self.lan else "127.0.0.1"
        last_error: OSError | None = None
        for port in range(self.preferred_port, self.preferred_port + PORT_ATTEMPTS):
            try:
                self.httpd = ThreadingHTTPServer((host, port), self.handler)
                break
            except OSError as exc:
                last_error = exc
        else:
            raise RuntimeError(f"No free port found from {self.preferred_port}: {last_error}")
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, name="http", daemon=True).start()

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None

    def set_lan(self, lan: bool) -> None:
        self.stop()
        self.lan = lan
        self.preferred_port = self.port
        self.start()

    @property
    def local_url(self) -> str:
        return f"http://localhost:{self.port}/"

    @property
    def network_urls(self) -> list[str]:
        return [f"http://{a}:{self.port}/" for a in lan_addresses()] if self.lan else []

    @property
    def network_url(self) -> str | None:
        urls = self.network_urls
        return urls[0] if urls else None

    def access_info(self) -> dict[str, object]:
        return {"lan": self.lan, "port": self.port, "local": self.local_url,
                "network": self.network_urls}


def make_icon_image():
    """Draw a small GPU-card icon so no image file needs to be shipped."""
    from PIL import Image, ImageDraw

    size = 64
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((4, 12, 60, 52), radius=9, fill=(57, 118, 232, 255))
    draw.ellipse((25, 21, 47, 43), fill=(255, 255, 255, 255))
    draw.ellipse((31, 27, 41, 37), fill=(57, 118, 232, 255))
    for x in (10, 15):
        draw.rectangle((x, 22, x + 2, 42), fill=(255, 255, 255, 200))
    draw.rectangle((12, 52, 44, 57), fill=(28, 155, 113, 255))
    return image


def inference_dialog(llama: LlamaTelemetry) -> None:
    """Small window to set the llama.cpp / Unsloth Studio address and API key."""
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title(f"{APP_NAME} · Inference server")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    frame = ttk.Frame(root, padding=16)
    frame.grid()
    wrap = 420

    ttk.Label(frame, text="Address", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w")
    address = tk.StringVar(value=llama.configured)
    ttk.Entry(frame, textvariable=address, width=52).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(2, 2))
    ttk.Label(frame, wraplength=wrap, foreground="#708098", justify="left",
              text="Leave as “auto” to find llama.cpp (port 8080) or Unsloth Studio (port 8888 or 8000) "
                   "on this PC. Or type an address such as http://127.0.0.1:8888. "
                   "Type “off” to hide the inference panel.").grid(row=2, column=0, columnspan=2, sticky="w")

    ttk.Label(frame, text="API key", font=("Segoe UI", 10, "bold")).grid(row=3, column=0, sticky="w", pady=(14, 0))
    key = tk.StringVar(value=llama.api_key or "")
    key_entry = ttk.Entry(frame, textvariable=key, width=52, show="•")
    key_entry.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(2, 2))
    show = tk.BooleanVar(value=False)
    ttk.Checkbutton(frame, text="Show key", variable=show,
                    command=lambda: key_entry.configure(show="" if show.get() else "•")).grid(row=5, column=0, sticky="w")
    ttk.Label(frame, wraplength=wrap, foreground="#708098", justify="left",
              text="Unsloth Studio needs one: in Unsloth, open Settings → API, create a key "
                   "(it starts with sk-unsloth-) and paste it here. A plain llama-server needs one only "
                   "if you started it with --api-key. The key is saved on this PC.").grid(
        row=6, column=0, columnspan=2, sticky="w")

    def save() -> None:
        url = address.get().strip() or "auto"
        api_key = key.get().strip() or None
        save_settings(llama_url=url, llama_api_key=api_key)
        llama.reconfigure(url, api_key)
        root.destroy()

    buttons = ttk.Frame(frame)
    buttons.grid(row=7, column=0, columnspan=2, sticky="e", pady=(16, 0))
    ttk.Button(buttons, text="Cancel", command=root.destroy).pack(side="right")
    ttk.Button(buttons, text="Save", command=save).pack(side="right", padx=(0, 8))
    root.bind("<Return>", lambda _e: save())
    root.bind("<Escape>", lambda _e: root.destroy())
    root.after(100, lambda: (root.focus_force(), key_entry.focus_set() if not key.get() else None))
    root.mainloop()


def run_tray(server: WebServer, telemetry: Telemetry, llama: LlamaTelemetry | None = None) -> bool:
    """Run the tray icon. Returns False if the tray libraries are missing."""
    try:
        import pystray
    except Exception:  # not installed, or no desktop/tray available
        return False

    def open_dashboard(icon=None, item=None) -> None:
        webbrowser.open(server.local_url)

    def toggle_lan(icon, item) -> None:
        try:
            server.set_lan(not server.lan)
        except (OSError, RuntimeError) as exc:
            icon.notify(f"Could not change network access: {exc}", APP_NAME)
            return
        save_settings(lan=server.lan)
        if server.lan and server.network_url:
            icon.notify(f"Open {server.network_url} on your phone or laptop.", APP_NAME)
        icon.update_menu()

    def copy_network_address(icon, item) -> None:
        url = server.network_url
        if url:
            copy_to_clipboard(url)
            icon.notify(f"Copied {url}", APP_NAME)

    dialog_open = threading.Event()

    def open_inference_dialog(icon, item) -> None:
        if llama is None or dialog_open.is_set():
            return

        def run() -> None:
            dialog_open.set()
            try:
                inference_dialog(llama)
            except Exception as exc:  # tkinter missing or no display
                icon.notify(f"Could not open the settings window: {exc}", APP_NAME)
            finally:
                dialog_open.clear()

        threading.Thread(target=run, name="inference-dialog", daemon=True).start()

    def quit_app(icon, item) -> None:
        icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem("Open dashboard", open_dashboard, default=True),
        pystray.MenuItem(lambda item: f"Running at {server.local_url}", None, enabled=False),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Allow phone / other devices", toggle_lan,
                         checked=lambda item: server.lan),
        pystray.MenuItem(lambda item: f"Network: {server.network_url or 'no network found'}", None,
                         enabled=False, visible=lambda item: server.lan),
        pystray.MenuItem("Copy network address", copy_network_address,
                         visible=lambda item: bool(server.lan and server.network_url)),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Inference server…", open_inference_dialog, visible=lambda item: llama is not None),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit", quit_app),
    )
    icon = pystray.Icon("gpu-monitor", make_icon_image(), APP_NAME, menu)
    icon.run()
    return True


def copy_to_clipboard(text: str) -> None:
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        root.clipboard_clear()
        root.clipboard_append(text)
        root.update()
        root.destroy()
    except Exception:  # clipboard is a convenience only
        pass


def run_console(server: WebServer) -> None:
    print(f"{APP_NAME} is running at {server.local_url}")
    for url in server.network_urls:
        print(f"On your phone or laptop, open {url}")
    print("Close this window or press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Live NVIDIA GPU dashboard in your browser.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port to use (default {DEFAULT_PORT})")
    parser.add_argument("--lan", action="store_true", default=None,
                        help="allow other devices on your network to view it (remembered)")
    parser.add_argument("--local-only", dest="lan", action="store_false",
                        help="only this PC can view it (remembered)")
    parser.add_argument("--llama-url", metavar="URL",
                        help="llama.cpp or Unsloth Studio address to read tokens/s from "
                             f"(default {DEFAULT_LLAMA_URL}, remembered); 'off' hides the inference panel")
    parser.add_argument("--llama-api-key", metavar="KEY",
                        help="Unsloth API key (sk-unsloth-...) or llama-server --api-key (remembered)")
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser on start")
    parser.add_argument("--console", action="store_true", help="run without the tray icon")
    args = parser.parse_args()

    settings = load_settings()
    if args.lan is None:
        lan = bool(settings.get("lan", False))
    else:
        lan = args.lan
        save_settings(lan=lan)

    if args.llama_url:
        save_settings(llama_url=args.llama_url.strip())
    if args.llama_api_key:
        save_settings(llama_api_key=args.llama_api_key.strip())
    llama_url = args.llama_url.strip() if args.llama_url else str(settings.get("llama_url") or DEFAULT_LLAMA_URL)
    api_key = (args.llama_api_key or settings.get("llama_api_key")
               or os.environ.get("UNSLOTH_API_KEY") or os.environ.get("LLAMA_API_KEY"))
    llama = LlamaTelemetry(llama_url, str(api_key) if api_key else None,
                           interval=SAMPLE_SECONDS, history_seconds=HISTORY_SECONDS)
    llama.start()

    system = SystemTelemetry(interval=SAMPLE_SECONDS, history_seconds=HISTORY_SECONDS)
    system.start()

    telemetry = Telemetry()
    telemetry.start()
    server = WebServer(telemetry, args.port, lan, llama, system)
    server.start()
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(server.local_url)).start()
    try:
        if args.console or not run_tray(server, telemetry, llama):
            run_console(server)
    finally:
        server.stop()
        telemetry.stop()
        llama.stop()
        system.stop()


if __name__ == "__main__":
    main()
