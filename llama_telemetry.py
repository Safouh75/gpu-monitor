"""Live inference speed (tokens per second) from a llama.cpp server.

llama-server's GET /slots endpoint (on by default) reports, for each slot,
whether it is busy and how many tokens it has generated so far for the current
request. Polling it every second and comparing counts gives a live tokens/s
figure, even in the middle of a long answer.

If llama-server was started with --metrics, GET /metrics is also read to get
the exact average speed of each finished request.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections import deque


DEFAULT_URL = "http://127.0.0.1:8080"
REQUEST_TIMEOUT = 1.5
MODEL_REFRESH_SECONDS = 30
# Speed of the last request is kept on screen this long after it finishes.
LAST_REQUEST_SECONDS = 15 * 60


def _number(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if number == number else None  # drop NaN


def parse_slot(slot: dict) -> tuple[object, object, bool, float | None]:
    """Return (slot id, task id, busy, tokens generated) across llama.cpp versions."""
    next_token = slot.get("next_token")
    if isinstance(next_token, list):  # some older builds wrap it in a list
        next_token = next_token[0] if next_token and isinstance(next_token[0], dict) else {}
    if not isinstance(next_token, dict):
        next_token = {}
    decoded = _number(next_token.get("n_decoded", slot.get("n_decoded")))
    busy = bool(slot.get("is_processing", slot.get("state", 0) not in (0, None)))
    return slot.get("id"), slot.get("id_task", slot.get("task_id")), busy, decoded


def parse_metrics(text: str) -> dict[str, float]:
    """Read the plain llamacpp:* values from Prometheus text format."""
    values: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("llamacpp:") or "{" in line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            number = _number(parts[1])
            if number is not None:
                values[parts[0][len("llamacpp:"):]] = number
    return values


class LlamaTelemetry:
    """Polls a llama.cpp server in the background and keeps a speed history."""

    def __init__(self, url: str = DEFAULT_URL, api_key: str | None = None,
                 interval: float = 1.0, history_seconds: int = 900) -> None:
        self.url = url.rstrip("/")
        self.api_key = api_key or None
        self.interval = interval
        self.history_seconds = history_seconds
        # Talk to the server directly, never through a system proxy.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.lock = threading.Lock()
        self.history: deque[tuple[float, float | None]] = deque()
        self.state = "connecting"     # connecting | offline | loading | idle | prompt | generating | error
        self.error: str | None = None
        self.tokens_per_second: float | None = None
        self.last_request_tps: float | None = None
        self.last_request_at: float | None = None
        self.active_slots = 0
        self.total_slots = 0
        self.model: str | None = None
        self.metrics_enabled: bool | None = None
        self._previous: dict[object, tuple[object, float]] = {}
        self._previous_time: float | None = None
        self._tasks: dict[tuple[object, object], list[float]] = {}
        self._previous_metrics: dict[str, float] | None = None
        self._model_checked = 0.0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="llama", daemon=True)

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def _run(self) -> None:
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                self.sample()
            except Exception as exc:  # never let the poller die
                with self.lock:
                    self.state, self.error = "error", str(exc)
            self.stop_event.wait(max(0.1, self.interval - (time.monotonic() - started)))

    # -- HTTP ----------------------------------------------------------------
    def _get(self, path: str) -> tuple[int, bytes]:
        request = urllib.request.Request(self.url + path, headers={"Accept": "application/json"})
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with self.opener.open(request, timeout=REQUEST_TIMEOUT) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    # -- sampling ------------------------------------------------------------
    def sample(self) -> None:
        now = time.monotonic()
        try:
            status, body = self._get("/slots")
        except (OSError, ValueError) as exc:
            self._record(now, "offline", None, f"No llama.cpp server at {self.url} ({_reason(exc)})")
            self._previous.clear()
            self._previous_time = None
            return

        if status == 503:
            self._record(now, "loading", None, "llama.cpp is loading a model")
            return
        if status in (401, 403):
            self._record(now, "error", None,
                         "llama.cpp needs an API key. Start GPU Monitor with --llama-api-key.")
            return
        if status == 501 or status == 404:
            self._record(now, "error", None,
                         "llama.cpp's /slots endpoint is turned off. Start llama-server without --no-slots.")
            return
        if status != 200:
            self._record(now, "error", None, f"llama.cpp answered HTTP {status}")
            return
        try:
            slots = json.loads(body)
        except ValueError:
            self._record(now, "error", None, "llama.cpp sent an unreadable /slots reply")
            return
        if isinstance(slots, dict):
            slots = slots.get("slots", [])
        slots = [slot for slot in slots if isinstance(slot, dict)]

        generated = 0.0
        busy_count = 0
        any_decoding = False
        current: dict[object, tuple[object, float]] = {}
        busy_ids: set[tuple[object, object]] = set()
        for slot in slots:
            slot_id, task_id, busy, decoded = parse_slot(slot)
            if decoded is None:
                continue
            current[slot_id] = (task_id, decoded)
            previous = self._previous.get(slot_id)
            if previous is not None and previous[0] == task_id:
                delta = decoded - previous[1]
            elif busy and self._previous_time is not None:
                delta = decoded          # a new request started since the last poll
            else:
                delta = 0.0
            if delta > 0:
                generated += delta
                any_decoding = True
            if busy:
                busy_count += 1
                key = (slot_id, task_id)
                busy_ids.add(key)
                if decoded > 0:
                    span = self._tasks.setdefault(key, [now, decoded, now, decoded])
                    span[2], span[3] = now, decoded

        self._finish_tasks(busy_ids)
        elapsed = now - self._previous_time if self._previous_time is not None else None
        self._previous = current
        self._previous_time = now
        speed = generated / elapsed if elapsed and elapsed > 0 else 0.0

        state = "generating" if any_decoding else "prompt" if busy_count else "idle"
        self._read_metrics(now)
        self._read_model(now)
        with self.lock:
            self.active_slots = busy_count
            self.total_slots = len(slots)
        self._record(now, state, speed, None)

    def _finish_tasks(self, busy_ids: set[tuple[object, object]]) -> None:
        """When a request stops, keep its average speed (used if /metrics is off)."""
        for key in list(self._tasks):
            if key in busy_ids:
                continue
            first_time, first_tokens, last_time, last_tokens = self._tasks.pop(key)
            span = last_time - first_time
            if span >= 1.0 and last_tokens > first_tokens and not self.metrics_enabled:
                with self.lock:
                    self.last_request_tps = (last_tokens - first_tokens) / span
                    self.last_request_at = time.monotonic()

    def _read_metrics(self, now: float) -> None:
        if self.metrics_enabled is False:
            return
        try:
            status, body = self._get("/metrics")
        except (OSError, ValueError):
            return
        if status != 200:
            self.metrics_enabled = False      # --metrics not set; stop asking
            return
        self.metrics_enabled = True
        values = parse_metrics(body.decode("utf-8", "replace"))
        previous = self._previous_metrics
        self._previous_metrics = values
        if not previous:
            return
        tokens = values.get("tokens_predicted_total", 0) - previous.get("tokens_predicted_total", 0)
        seconds = (values.get("tokens_predicted_seconds_total", 0)
                   - previous.get("tokens_predicted_seconds_total", 0))
        if tokens > 0 and seconds > 0:
            with self.lock:
                self.last_request_tps = tokens / seconds
                self.last_request_at = now

    def _read_model(self, now: float) -> None:
        if now - self._model_checked < MODEL_REFRESH_SECONDS and self.model is not None:
            return
        self._model_checked = now
        try:
            status, body = self._get("/v1/models")
            if status == 200:
                data = json.loads(body).get("data") or []
                if data and isinstance(data[0], dict) and data[0].get("id"):
                    model = str(data[0]["id"])
                    # Show the file name, not the full path, for GGUF paths.
                    model = model.replace("\\", "/").rsplit("/", 1)[-1]
                    with self.lock:
                        self.model = model
        except (OSError, ValueError, AttributeError):
            pass

    def _record(self, now: float, state: str, speed: float | None, error: str | None) -> None:
        with self.lock:
            self.state = state
            self.error = error
            self.tokens_per_second = speed
            if state in ("offline", "loading", "error"):
                self.active_slots = 0
            self.history.append((now, speed))
            while self.history and self.history[0][0] < now - self.history_seconds:
                self.history.popleft()

    def snapshot(self) -> dict[str, object]:
        now = time.monotonic()
        with self.lock:
            last = self.last_request_tps
            if self.last_request_at is not None and now - self.last_request_at > LAST_REQUEST_SECONDS:
                last = None
            return {
                "url": self.url,
                "state": self.state,
                "error": self.error,
                "tps": round(self.tokens_per_second, 1) if self.tokens_per_second is not None else None,
                "lastRequestTps": round(last, 1) if last is not None else None,
                "activeSlots": self.active_slots,
                "totalSlots": self.total_slots,
                "model": self.model,
                "metrics": bool(self.metrics_enabled),
                "history": [[round(now - t, 1), round(v, 1) if v is not None else None]
                            for t, v in self.history],
            }


def _reason(exc: BaseException) -> str:
    reason = getattr(exc, "reason", None)
    text = str(reason if reason is not None else exc)
    return "not running" if "refused" in text.lower() else text
