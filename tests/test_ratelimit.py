"""Pre-launch hardening: telegram_bot.ratelimit.RateLimiter -- minimal
in-memory, per-user sliding-window limiter (no Redis, see its module
docstring)."""
from __future__ import annotations

from telegram_bot.ratelimit import RateLimiter


def test_allows_up_to_max_events_within_the_window():
    limiter = RateLimiter(max_events=3, window_seconds=60.0)
    assert limiter.allow(1) is True
    assert limiter.allow(1) is True
    assert limiter.allow(1) is True


def test_rejects_the_event_beyond_max_within_the_window():
    limiter = RateLimiter(max_events=3, window_seconds=60.0)
    for _ in range(3):
        assert limiter.allow(1) is True
    assert limiter.allow(1) is False


def test_different_users_have_independent_limits():
    limiter = RateLimiter(max_events=1, window_seconds=60.0)
    assert limiter.allow(1) is True
    assert limiter.allow(1) is False
    assert limiter.allow(2) is True  # a different user_id is unaffected


def test_old_events_outside_the_window_are_pruned(monkeypatch):
    import telegram_bot.ratelimit as ratelimit_module

    current_time = [1000.0]
    monkeypatch.setattr(ratelimit_module.time, "monotonic", lambda: current_time[0])

    limiter = RateLimiter(max_events=1, window_seconds=10.0)
    assert limiter.allow(1) is True
    assert limiter.allow(1) is False  # still within the window

    current_time[0] += 11.0  # advance past the window
    assert limiter.allow(1) is True  # the old event has been pruned
