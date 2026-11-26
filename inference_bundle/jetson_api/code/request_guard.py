"""Bounded per-client inference admission control."""
from __future__ import annotations

from collections import defaultdict, deque
from threading import Lock
import time


class RequestGuard:
    def __init__(self, *, max_requests: int = 10, window_seconds: float = 60.0, max_inflight: int = 2) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_inflight = max_inflight
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._inflight = 0
        self._lock = Lock()

    def acquire(self, client_id: str) -> tuple[bool, float]:
        now = time.monotonic()
        with self._lock:
            timestamps = self._requests[client_id]
            cutoff = now - self.window_seconds
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()
            if self._inflight >= self.max_inflight:
                return False, 1.0
            if len(timestamps) >= self.max_requests:
                return False, max(1.0, timestamps[0] + self.window_seconds - now)
            timestamps.append(now)
            self._inflight += 1
            return True, 0.0

    def release(self) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)
