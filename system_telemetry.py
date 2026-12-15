"""CPU, RAM and disk activity (IOPS) of this PC, read with psutil.

IOPS are the number of read and write operations per second, totalled across
all drives. They are worked out from the operating system's disk counters by
comparing two readings, so the first figure appears one second after start.
"""

from __future__ import annotations

import os
import platform
import threading
import time
from collections import deque

try:
    import psutil
except ImportError:  # the dashboard explains how to install it
    psutil = None


GB = 1024 ** 3
MB = 1024 ** 2


def cpu_name() -> str:
    """A readable processor name, e.g. 'AMD Ryzen 9 7950X 16-Core Processor'."""
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as info:
            for line in info:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "CPU"


class SystemTelemetry:
    """Samples CPU, memory and disks in the background and keeps a history."""

    def __init__(self, interval: float = 1.0, history_seconds: int = 900) -> None:
        self.interval = interval
        self.history_seconds = history_seconds
        self.lock = threading.Lock()
        self.history: deque[tuple] = deque()
        self.latest: dict[str, object] = {}
        self.error: str | None = None if psutil else (
            "CPU, RAM and disk readings need the psutil library. "
            "Run run_web_monitor.bat again (it installs it), or: py -3 -m pip install psutil")
        self.name = cpu_name()
        self._previous_disk = None
        self._previous_time: float | None = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="system", daemon=True)

    def start(self) -> None:
        if psutil is None:
            return
        psutil.cpu_percent(interval=None)          # prime the CPU counter
        psutil.cpu_percent(interval=None, percpu=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def _run(self) -> None:
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                self.sample()
            except Exception as exc:  # keep running whatever happens
                with self.lock:
                    self.error = f"Could not read system stats: {exc}"
            self.stop_event.wait(max(0.1, self.interval - (time.monotonic() - started)))

    def sample(self) -> None:
        now = time.monotonic()
        cpu = psutil.cpu_percent(interval=None)
        per_core = psutil.cpu_percent(interval=None, percpu=True)
        try:
            frequency = psutil.cpu_freq()
            mhz = frequency.current if frequency else None
        except (OSError, NotImplementedError, AttributeError):
            mhz = None
        memory = psutil.virtual_memory()
        try:
            swap = psutil.swap_memory()
            swap_used, swap_total = swap.used / GB, swap.total / GB
        except (OSError, RuntimeError):
            swap_used = swap_total = None

        read_iops = write_iops = read_mbs = write_mbs = None
        disk_note = None
        try:
            disk = psutil.disk_io_counters(perdisk=False, nowrap=True)
        except (OSError, RuntimeError):
            disk = None
        if disk is None:
            disk_note = "Disk counters are turned off in Windows (run 'diskperf -y' as administrator)"
        elif self._previous_disk is not None and self._previous_time is not None:
            elapsed = now - self._previous_time
            if elapsed > 0:
                read_iops = max(0, disk.read_count - self._previous_disk.read_count) / elapsed
                write_iops = max(0, disk.write_count - self._previous_disk.write_count) / elapsed
                read_mbs = max(0, disk.read_bytes - self._previous_disk.read_bytes) / elapsed / MB
                write_mbs = max(0, disk.write_bytes - self._previous_disk.write_bytes) / elapsed / MB
        self._previous_disk = disk
        self._previous_time = now

        latest = {
            "cpu": cpu,
            "cores": len(per_core),
            "physicalCores": psutil.cpu_count(logical=False),
            "busiestCore": max(per_core) if per_core else None,
            "mhz": mhz,
            "ramUsed": (memory.total - memory.available) / GB,
            "ramTotal": memory.total / GB,
            "ramPercent": memory.percent,
            "swapUsed": swap_used,
            "swapTotal": swap_total,
            "readIops": read_iops,
            "writeIops": write_iops,
            "readMBs": read_mbs,
            "writeMBs": write_mbs,
            "diskNote": disk_note,
        }
        with self.lock:
            self.latest = latest
            self.error = None
            self.history.append((now, cpu, latest["ramUsed"], read_iops, write_iops))
            while self.history and self.history[0][0] < now - self.history_seconds:
                self.history.popleft()

    def snapshot(self) -> dict[str, object]:
        now = time.monotonic()

        def r(value: object, digits: int) -> object:
            if value is None:
                return None
            return round(value) if digits == 0 else round(value, digits)  # type: ignore[arg-type]

        with self.lock:
            latest = {key: r(value, 2) if isinstance(value, float) else value
                      for key, value in self.latest.items()}
            return {
                "ok": self.error is None and bool(self.latest),
                "error": self.error,
                "name": self.name,
                "latest": latest,
                "history": [[r(now - t, 1), r(cpu, 0), r(ram, 2), r(rd, 0), r(wr, 0)]
                            for t, cpu, ram, rd, wr in self.history],
            }
