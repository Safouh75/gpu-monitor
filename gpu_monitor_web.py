#!/usr/bin/env python3
"""GPU Monitor, web edition.

Runs a small local web server that polls nvidia-smi and serves a live dashboard
in your browser. A system-tray icon lets you open the dashboard, allow other
devices on your network to view it, or quit. If the tray libraries (pystray and
Pillow) are not installed, it runs in a console window instead.

Usage:
    python gpu_monitor_web.py            # dashboard on this PC only
    python gpu_monitor_web.py --lan      # also viewable from your phone or laptop
    python gpu_monitor_web.py --port 9000 --no-browser
"""

from __future__ import annotations

import argparse
import json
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


APP_NAME = "GPU Monitor"
DEFAULT_PORT = 8765
PORT_ATTEMPTS = 20
SAMPLE_SECONDS = 1.0
HISTORY_SECONDS = 300


def resource_path(name: str) -> Path:
    """Locate a bundled file both from source and inside a PyInstaller .exe."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / name


def lan_address() -> str | None:
    """Best guess at this PC's address on the local network."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))  # no packets are sent
            address = probe.getsockname()[0]
        return None if address.startswith("127.") else address
    except OSError:
        return None


class Telemetry:
    """Polls nvidia-smi in the background and keeps five minutes of history."""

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
                index: [[round(now - t, 2), temp, power,
                         round(mem, 3) if mem is not None else None, util]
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
    page: bytes

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", self.page)
        elif path == "/api/state":
            body = json.dumps(self.telemetry.snapshot(), separators=(",", ":")).encode()
            self._send(200, "application/json", body)
        elif path == "/favicon.ico":
            self._send(204, "text/plain", b"")
        else:
            self._send(404, "text/plain; charset=utf-8", b"Not found")

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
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

    def __init__(self, telemetry: Telemetry, port: int, lan: bool) -> None:
        handler = type("Handler", (DashboardHandler,), {
            "telemetry": telemetry,
            "page": resource_path("web/index.html").read_bytes(),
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
    def network_url(self) -> str | None:
        address = lan_address() if self.lan else None
        return f"http://{address}:{self.port}/" if address else None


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


def run_tray(server: WebServer, telemetry: Telemetry) -> bool:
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
        if server.lan and server.network_url:
            icon.notify(f"Open {server.network_url} on your phone or laptop.", APP_NAME)
        icon.update_menu()

    def copy_network_address(icon, item) -> None:
        url = server.network_url
        if url:
            copy_to_clipboard(url)
            icon.notify(f"Copied {url}", APP_NAME)

    def quit_app(icon, item) -> None:
        icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem("Open dashboard", open_dashboard, default=True),
        pystray.MenuItem(lambda item: f"Running at {server.local_url}", None, enabled=False),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Allow phone / other devices", toggle_lan,
                         checked=lambda item: server.lan),
        pystray.MenuItem("Copy network address", copy_network_address,
                         visible=lambda item: server.lan),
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
    if server.network_url:
        print(f"On your phone or laptop, open {server.network_url}")
    print("Close this window or press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Live NVIDIA GPU dashboard in your browser.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port to use (default {DEFAULT_PORT})")
    parser.add_argument("--lan", action="store_true", help="allow other devices on your network to view it")
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser on start")
    parser.add_argument("--console", action="store_true", help="run without the tray icon")
    args = parser.parse_args()

    telemetry = Telemetry()
    telemetry.start()
    server = WebServer(telemetry, args.port, args.lan)
    server.start()
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(server.local_url)).start()
    try:
        if args.console or not run_tray(server, telemetry):
            run_console(server)
    finally:
        server.stop()
        telemetry.stop()


if __name__ == "__main__":
    main()
