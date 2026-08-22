"""Pre-launch hardening: minimal in-memory, per-user rate limiting.

No Redis, no external service -- explicit MVP scope (deploy prompt: "не
нужна Redis-инфраструктура"). A single process, single dict, sliding-window
counter per telegram_user_id. Lost on restart, which is fine: the goal is
protecting the running process from a burst of messages or repeated
analysis triggers from one user, not a durable audit trail.

Two independent limiters are used (see handlers.py):
  - a GENERAL message limiter (guards against dozens-of-messages-in-a-row
    spam on any handler);
  - a stricter ANALYSIS limiter (guards specifically against a user
    repeatedly triggering full MediaPipe analysis runs, which are the
    expensive, CPU-bound operation this bot does -- see services.run_analysis's
    extractor_lock docstring for why a queue of these is the real cost).
"""
from __future__ import annotations

import time
from collections import deque


class RateLimiter:
    """Fixed-window-ish sliding limiter: allows at most `max_events` calls
    to `allow(key)` within any trailing `window_seconds` period for the
    same key. Old timestamps are pruned lazily on each call -- no
    background task, no cleanup thread, bounded by the fact that a user
    who stops sending messages simply stops accumulating entries."""

    def __init__(self, max_events: int, window_seconds: float) -> None:
        self._max_events = max_events
        self._window_seconds = window_seconds
        self._events: dict[int, deque[float]] = {}

    def allow(self, key: int) -> bool:
        now = time.monotonic()
        bucket = self._events.setdefault(key, deque())
        cutoff = now - self._window_seconds
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self._max_events:
            return False
        bucket.append(now)
        return True
