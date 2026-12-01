#!/usr/bin/env python3
"""A small Tkinter dashboard for NVIDIA GPU telemetry from nvidia-smi."""

from __future__ import annotations

import csv
import math
import shutil
import subprocess
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from time import monotonic
from tkinter import ttk


QUERY_FIELDS = (
    "index,name,temperature.gpu,power.draw,power.limit,power.max_limit,"
    "memory.used,memory.total,utilization.gpu"
)
LEGACY_QUERY_FIELDS = (
    "index,name,temperature.gpu,power.draw,power.limit,"
    "memory.used,memory.total,utilization.gpu"
)
BG = "#f3f6fb"
CARD = "#ffffff"
INK = "#17243a"
MUTED = "#708098"
BLUE = "#3976e8"
GREEN = "#1c9b71"
AMBER = "#e5a336"
RED = "#d85b5b"
HISTORY_SECONDS = 300
# Stop a console window flashing on every poll when running as a windowed .exe.
NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if hasattr(subprocess, "CREATE_NO_WINDOW") else {}
HistorySample = tuple[float, float | None, float | None, float | None, float | None]


def find_nvidia_smi() -> str | None:
    """Find nvidia-smi on PATH or in common NVIDIA driver locations."""
    found = shutil.which("nvidia-smi")
    if found:
        return found
    candidates = (
        Path("C:/Windows/System32/nvidia-smi.exe"),
        Path("C:/Program Files/NVIDIA Corporation/NVSMI/nvidia-smi.exe"),
        Path("/usr/bin/nvidia-smi"),
        Path("/usr/local/bin/nvidia-smi"),
    )
    return next((str(path) for path in candidates if path.is_file()), None)


def parse_number(value: str) -> float | None:
    value = value.strip()
    if not value or value.upper() in {"N/A", "[N/A]", "NOT SUPPORTED", "UNKNOWN"}:
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except ValueError:
        return None


def read_gpus(executable: str) -> list[dict[str, object]]:
    result = subprocess.run(
        [executable, f"--query-gpu={QUERY_FIELDS}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=4, check=False, **NO_WINDOW,
    )
    has_max_limit = result.returncode == 0
    if not has_max_limit:
        # Older drivers may not expose power.max_limit. Use their reported
        # power.limit as the best available scale instead of a fixed wattage.
        result = subprocess.run(
            [executable, f"--query-gpu={LEGACY_QUERY_FIELDS}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4, check=False, **NO_WINDOW,
        )
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip() or "nvidia-smi returned an error."
        raise RuntimeError(message)
    records = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
    gpus = []
    for row in records:
        if len(row) < (9 if has_max_limit else 8):
            continue
        memory_offset = 6 if has_max_limit else 5
        power_limit = parse_number(row[4])
        gpus.append({
            "index": row[0].strip(),
            "name": row[1].strip(),
            "temperature": parse_number(row[2]),
            "power": parse_number(row[3]),
            "power_limit": power_limit,
            "power_max_limit": parse_number(row[5]) if has_max_limit else power_limit,
            "memory_used": parse_number(row[memory_offset]),
            "memory_total": parse_number(row[memory_offset + 1]),
            "utilization": parse_number(row[memory_offset + 2]),
        })
    if not gpus:
        raise RuntimeError("No NVIDIA GPUs were returned by nvidia-smi.")
    return gpus


def shown(value: object, suffix: str = "", digits: int = 0) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}{suffix}"


def memory_text(used: object, total: object) -> str:
    if used is None or total is None:
        return "—"
    used_gb = float(used) / 1024
    total_gb = float(total) / 1024
    return f"{used_gb:.1f} / {total_gb:.1f} GB"


class GpuMonitor(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("GPU Monitor")
        self.geometry("980x700")
        self.minsize(840, 500)
        self.configure(bg=BG)
        self.executable = find_nvidia_smi()
        self.interval = tk.StringVar(value="2 seconds")
        self.status_text = tk.StringVar(value="Looking for NVIDIA GPU…")
        self.last_updated = tk.StringVar(value="Waiting for first reading")
        self.refresh_job: str | None = None
        self.histories: dict[str, deque[HistorySample]] = {}

        self._style()
        self._build()
        self.after(250, self.refresh)

    def _style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=CARD)
        style.configure("TLabel", background=BG, foreground=INK, font=("Segoe UI", 10))
        style.configure("Card.TLabel", background=CARD, foreground=INK, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("CardMuted.TLabel", background=CARD, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=BG, foreground=INK, font=("Segoe UI", 22, "bold"))
        style.configure("Metric.TLabel", background=CARD, foreground=INK, font=("Segoe UI", 19, "bold"))
        style.configure("Section.TLabel", background=CARD, foreground=MUTED, font=("Segoe UI", 9, "bold"))
        style.configure("TCombobox", padding=5, font=("Segoe UI", 9))
        for name, color in (("Blue", BLUE), ("Green", GREEN), ("Amber", AMBER), ("Red", RED)):
            style.configure(f"{name}.Horizontal.TProgressbar", troughcolor="#edf1f7", background=color, bordercolor="#edf1f7", lightcolor=color, darkcolor=color, thickness=7)

    def _build(self) -> None:
        self.outer = ttk.Frame(self, padding=(28, 24, 28, 20))
        self.outer.pack(fill="both", expand=True)

        top = ttk.Frame(self.outer)
        top.pack(fill="x")
        title_box = ttk.Frame(top)
        title_box.pack(side="left", fill="x", expand=True)
        ttk.Label(title_box, text="GPU Monitor", style="Title.TLabel").pack(anchor="w")
        ttk.Label(title_box, text="Live temperature, power draw and memory usage", style="Muted.TLabel").pack(anchor="w", pady=(3, 0))

        controls = ttk.Frame(top)
        controls.pack(side="right", anchor="ne", padx=(16, 0), pady=(5, 0))
        ttk.Label(controls, text="Refresh", style="Muted.TLabel").pack(side="left", padx=(0, 8))
        self.interval_box = ttk.Combobox(controls, textvariable=self.interval, values=("1 second", "2 seconds", "5 seconds"), state="readonly", width=11)
        self.interval_box.pack(side="left")
        self.interval_box.bind("<<ComboboxSelected>>", lambda _event: self.refresh())

        status = ttk.Frame(self.outer)
        status.pack(fill="x", pady=(20, 14))
        self.dot = tk.Canvas(status, width=10, height=10, bg=BG, highlightthickness=0)
        self.dot.pack(side="left", padx=(1, 8), pady=2)
        self.dot_id = self.dot.create_oval(1, 1, 9, 9, fill=AMBER, outline="")
        ttk.Label(status, textvariable=self.status_text, style="TLabel").pack(side="left")
        ttk.Label(status, textvariable=self.last_updated, style="Muted.TLabel").pack(side="right")

        self.cards = ttk.Frame(self.outer)
        self.cards.pack(fill="both", expand=True)
        self.cards.columnconfigure(0, weight=1, uniform="gpu")
        self.cards.columnconfigure(1, weight=1, uniform="gpu")
        self.cards.rowconfigure(0, weight=1)

        self.message = ttk.Frame(self.cards, style="Card.TFrame", padding=26)
        ttk.Label(self.message, text="Waiting for GPU data", style="Metric.TLabel").pack(anchor="w")
        self.message_detail = ttk.Label(self.message, text="nvidia-smi readings will appear here.", style="CardMuted.TLabel", wraplength=650, justify="left")
        self.message_detail.pack(anchor="w", pady=(10, 0))
        self.message.grid(row=0, column=0, columnspan=2, sticky="nsew")

        foot = ttk.Frame(self.outer)
        foot.pack(fill="x", pady=(13, 0))
        ttk.Label(foot, text="Data provided by NVIDIA System Management Interface", style="Muted.TLabel").pack(side="left")
        ttk.Label(foot, text="No background service required", style="Muted.TLabel").pack(side="right")

    def _make_card(self, gpu: dict[str, object], column: int, row: int, *, single: bool) -> None:
        card = ttk.Frame(self.cards, style="Card.TFrame", padding=(22, 18, 22, 20))
        card.grid(row=row, column=column, columnspan=2 if single else 1,
                  sticky="nsew", padx=0 if single else (0, 8) if column == 0 else (8, 0),
                  pady=(0, 14))
        card.columnconfigure(1, weight=1)

        heading = ttk.Frame(card, style="Card.TFrame")
        heading.grid(row=0, column=0, columnspan=2, sticky="ew")
        heading.columnconfigure(0, weight=1)
        ttk.Label(heading, text=f"GPU {gpu['index']}", style="CardMuted.TLabel", font=("Segoe UI", 9, "bold")).grid(row=0, column=0, sticky="w")
        util = gpu["utilization"]
        util_text = f"{shown(util, '%')} utilization" if util is not None else "Utilization unavailable"
        ttk.Label(heading, text=util_text, style="CardMuted.TLabel").grid(row=0, column=1, sticky="e")
        ttk.Label(card, text=str(gpu["name"]), style="Card.TLabel", font=("Segoe UI", 12, "bold"), wraplength=400).grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 17))

        temp = gpu["temperature"]
        self._metric(card, 2, "TEMPERATURE", shown(temp, "°C"), f"{'Cool and steady' if temp is not None and temp < 65 else 'Warm' if temp is not None and temp < 80 else 'Running hot' if temp is not None else 'Sensor unavailable'}", self._temperature_color(temp), self._percent(temp, 100))

        power = gpu["power"]
        limit = gpu["power_limit"]
        max_power = gpu.get("power_max_limit") or limit
        power_note = f"of {shown(max_power, ' W')} max" if max_power is not None else "Board power draw"
        power_ratio = (float(power) / float(max_power)) if power is not None and max_power else None
        self._metric(card, 3, "POWER DRAW", shown(power, " W", 1), power_note, BLUE, power_ratio)

        used = gpu["memory_used"]
        total = gpu["memory_total"]
        mem_ratio = (float(used) / float(total)) if used is not None and total else None
        self._metric(card, 4, "MEMORY ALLOCATION · GB", memory_text(used, total), "Used / total VRAM in GB", GREEN, mem_ratio, compact=True)
        chart = tk.Canvas(card, width=190, height=330, bg=CARD, highlightthickness=0)
        chart.grid(row=2, column=1, rowspan=3, sticky="nsew", padx=(14, 0))
        history = self.histories[str(gpu["index"])]
        observed_power = max((sample[2] or 0 for sample in history), default=0)
        observed_memory = max((sample[3] or 0 for sample in history), default=0)
        power_ceiling = float(max_power) if max_power is not None and float(max_power) > 0 else max(observed_power, 1)
        memory_ceiling = (float(total) / 1024 if total is not None else 0)
        if memory_ceiling <= 0:
            memory_ceiling = max(observed_memory, 1)
        series = (
            ("Temperature", "°C", "#b55d16", 90, 0, 0),
            ("Power draw", "W", BLUE, power_ceiling, 1, 0),
            ("VRAM used", "GB", GREEN, memory_ceiling, 2, 1),
            ("GPU utilization", "%", AMBER, 100, 3, 0),
        )
        chart.bind("<Configure>", lambda event, h=history, s=series: self._draw_history(event.widget, h, s))

    @staticmethod
    def _draw_history(chart: tk.Canvas, history: deque[HistorySample], series: tuple) -> None:
        chart.delete("all")
        if not history:
            return
        width, height = chart.winfo_width(), chart.winfo_height()
        left, right = 54, width - 6
        lane_height = (height - 42) / len(series)
        end = history[-1][0]
        start = end - HISTORY_SECONDS
        chart.create_text(6, 0, anchor="nw", text="LIVE HISTORY", fill=MUTED,
                          font=("Segoe UI", 9, "bold"))
        for column, (label, unit, color, ceiling, value_index, precision) in enumerate(series, start=1):
            ceiling = max(float(ceiling), 1e-9)
            top = 20 + (column - 1) * lane_height
            baseline = top + lane_height - 9
            plot_top = top + 22
            chart.create_text(6, top, anchor="nw", text=f"{label} · {unit}", fill=color, font=("Segoe UI", 8))
            chart.create_rectangle(left, plot_top, right, baseline, fill="#fafbfd", outline="")
            for level in range(5):
                fraction = level / 4
                y = baseline - (baseline - plot_top) * fraction
                chart.create_line(left, y, right, y, fill="#e9edf4")
                tick = ceiling * fraction
                chart.create_text(left - 5, y, anchor="e", text=f"{tick:.{precision}f} {unit}",
                                  fill=MUTED, font=("Segoe UI", 7))
            points = []
            for timestamp, *values in history:
                value = values[value_index]
                if value is None:
                    GpuMonitor._draw_trace(chart, points, color)
                    points.clear()
                    continue
                x = left + (right - left) * (timestamp - start) / HISTORY_SECONDS
                fraction = min(1, max(0, value / ceiling))
                y = baseline - (baseline - plot_top) * fraction
                points.append((x, y))
            GpuMonitor._draw_trace(chart, points, color)
        chart.create_text(left, height - 2, anchor="sw", text="5 min ago", fill=MUTED,
                          font=("Segoe UI", 8))
        chart.create_text(right, height - 2, anchor="se", text="Latest", fill=MUTED,
                          font=("Segoe UI", 8))

    @staticmethod
    def _draw_trace(chart: tk.Canvas, points: list[tuple[float, float]], color: str) -> None:
        if len(points) > 1:
            chart.create_line(*points, fill=color, width=2)
        elif points:
            x, y = points[0]
            chart.create_oval(x - 2, y - 2, x + 2, y + 2, fill=color, outline="")

    def _record_history(self, gpus: list[dict[str, object]]) -> None:
        now = monotonic()
        readings = {str(gpu["index"]): gpu for gpu in gpus}
        for index in readings:
            self.histories.setdefault(index, deque())
        for index, history in self.histories.items():
            gpu = readings.get(index, {})
            used = gpu.get("memory_used")
            history.append((now, gpu.get("temperature"), gpu.get("power"),
                            float(used) / 1024 if used is not None else None,
                            gpu.get("utilization")))
            while history[0][0] < now - HISTORY_SECONDS:
                history.popleft()

    def _metric(self, card: ttk.Frame, row: int, label: str, value: str, note: str, color: str, fraction: float | None, compact: bool = False) -> None:
        block = ttk.Frame(card, style="Card.TFrame")
        block.grid(row=row, column=0, sticky="ew", pady=(0, 13))
        block.columnconfigure(0, weight=1)
        ttk.Label(block, text=label, style="Section.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(block, text=value, style="Metric.TLabel", font=("Segoe UI", 16 if compact else 20, "bold")).grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Label(block, text=note, style="CardMuted.TLabel").grid(row=2, column=0, sticky="w", pady=(1, 7))
        style = "Red" if color == RED else "Amber" if color == AMBER else "Green" if color == GREEN else "Blue"
        bar = ttk.Progressbar(block, style=f"{style}.Horizontal.TProgressbar", maximum=100, mode="determinate")
        bar.grid(row=3, column=0, sticky="ew")
        bar["value"] = min(100, max(0, (fraction or 0) * 100))

    @staticmethod
    def _temperature_color(temp: object) -> str:
        if temp is None:
            return BLUE
        return RED if float(temp) >= 80 else AMBER if float(temp) >= 65 else GREEN

    @staticmethod
    def _percent(value: object, maximum: float) -> float | None:
        return float(value) / maximum if value is not None else None

    def refresh(self) -> None:
        if self.refresh_job is not None:
            try:
                self.after_cancel(self.refresh_job)
            except tk.TclError:
                pass
            self.refresh_job = None
        if self.executable is None:
            self._show_error("nvidia-smi was not found. Install the NVIDIA driver and run this app on a computer with an NVIDIA GPU.")
        else:
            try:
                gpus = read_gpus(self.executable)
                self._show_gpus(gpus)
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                self._show_error(str(exc))
        seconds = int(self.interval.get().split()[0])
        self.refresh_job = self.after(seconds * 1000, self.refresh)

    def _clear_cards(self) -> None:
        for child in self.cards.winfo_children():
            if child is not self.message:
                child.destroy()

    def _show_error(self, detail: str) -> None:
        self._record_history([])
        self._clear_cards()
        self.message.grid(row=0, column=0, columnspan=2, sticky="nsew")
        self.message.winfo_children()[0].configure(text="GPU data unavailable")
        self.message_detail.configure(text=detail)
        self.status_text.set("Waiting for NVIDIA telemetry")
        self.dot.itemconfigure(self.dot_id, fill=AMBER)
        self.last_updated.set("Will retry automatically")

    def _show_gpus(self, gpus: list[dict[str, object]]) -> None:
        self._record_history(gpus)
        self._clear_cards()
        self.message.grid_remove()
        for i, gpu in enumerate(gpus):
            self._make_card(gpu, i % 2, i // 2, single=len(gpus) == 1)
        self.status_text.set(f"Live · {len(gpus)} NVIDIA GPU{'s' if len(gpus) != 1 else ''} detected")
        self.dot.itemconfigure(self.dot_id, fill=GREEN)
        self.last_updated.set(f"Updated {datetime.now().strftime('%H:%M:%S')}")


if __name__ == "__main__":
    GpuMonitor().mainloop()
