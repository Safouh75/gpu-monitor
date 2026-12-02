"""Read NVIDIA GPU telemetry from nvidia-smi.

Shared by the desktop app (gpu_monitor.py) and the web app (gpu_monitor_web.py).
"""

from __future__ import annotations

import csv
import math
import shutil
import subprocess
from pathlib import Path


QUERY_FIELDS = (
    "index,name,temperature.gpu,power.draw,power.limit,power.max_limit,"
    "memory.used,memory.total,utilization.gpu"
)
LEGACY_QUERY_FIELDS = (
    "index,name,temperature.gpu,power.draw,power.limit,"
    "memory.used,memory.total,utilization.gpu"
)
# Stop a console window flashing on every poll when running as a windowed .exe.
NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if hasattr(subprocess, "CREATE_NO_WINDOW") else {}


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
