"""
A tiny thread-safe token-bucket rate limiter plus a `requests` session helper
with retry/back-off. Used to stay polite to SEC EDGAR (<= 10 req/sec).
"""
from __future__ import annotations

import threading
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class RateLimiter:
    """Block until a request slot is free, capped at `max_per_sec` calls/sec."""

    def __init__(self, max_per_sec: float):
        self.min_interval = 1.0 / float(max_per_sec)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                time.sleep(self._next_allowed - now)
                now = time.monotonic()
            self._next_allowed = max(now, self._next_allowed) + self.min_interval


def build_session(user_agent: str, max_retries: int = 4) -> requests.Session:
    """A requests session with a descriptive UA and exponential back-off retry."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
        }
    )
    retry = Retry(
        total=max_retries,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "POST"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session
