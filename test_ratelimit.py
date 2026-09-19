"""Tests for the shared rate limiter. Offline, and instant: a fake clock.

Run:  pytest test_ratelimit.py -q
"""

import threading

import pytest

import ratelimit
from ratelimit import WINDOW_SECONDS, RateLimiter


class FakeClock:
    """A clock that only moves when something sleeps on it."""

    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0, f"never sleep a negative duration, got {seconds}"
        self.slept.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


def make(max_per_minute, clock):
    return RateLimiter(max_per_minute, clock=clock.time, sleep=clock.sleep)


def test_calls_under_the_limit_never_wait(clock):
    limiter = make(5, clock)
    assert [limiter.acquire() for _ in range(5)] == [0.0] * 5
    assert clock.slept == []  # the common case: a 22-call run at 60/min


def test_the_call_over_the_limit_waits_for_the_oldest_to_age_out(clock):
    limiter = make(3, clock)
    for _ in range(3):
        limiter.acquire()

    clock.advance(10)  # 10s into the window
    waited = limiter.acquire()

    # The oldest call was at t=0 of the window, so it leaves 60s later: 50s away.
    assert waited == pytest.approx(WINDOW_SECONDS - 10)
    assert clock.slept == [pytest.approx(WINDOW_SECONDS - 10)]


def test_a_slot_frees_up_once_the_window_rolls_past(clock):
    limiter = make(2, clock)
    limiter.acquire()
    limiter.acquire()

    clock.advance(WINDOW_SECONDS + 1)  # both calls are now outside the window
    assert limiter.acquire() == 0.0
    assert clock.slept == []


def test_zero_disables_the_limiter_entirely(clock):
    limiter = make(0, clock)
    assert limiter.enabled is False
    assert [limiter.acquire() for _ in range(500)] == [0.0] * 500
    assert clock.slept == []


def test_a_negative_limit_is_treated_as_disabled(clock):
    assert make(-5, clock).enabled is False


def test_reset_clears_the_window(clock):
    limiter = make(1, clock)
    limiter.acquire()
    limiter.reset()
    assert limiter.acquire() == 0.0  # would otherwise have waited a full window


def test_the_limit_holds_across_threads():
    """Stage 2 calls run on a thread pool, so acquire() must be thread-safe."""
    limiter = RateLimiter(20, sleep=lambda seconds: None)  # real clock, never sleeps
    taken = []
    lock = threading.Lock()

    def worker():
        limiter.acquire()
        with lock:
            taken.append(1)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(taken) == 20
    assert len(limiter._recent) == 20  # every slot accounted for exactly once


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def test_the_limit_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("SILAH_MAX_REQUESTS_PER_MINUTE", "5")
    assert ratelimit._configured_limit() == 5


def test_an_unset_limit_falls_back_to_the_default(monkeypatch):
    monkeypatch.delenv("SILAH_MAX_REQUESTS_PER_MINUTE", raising=False)
    assert ratelimit._configured_limit() == ratelimit.DEFAULT_MAX_REQUESTS_PER_MINUTE


def test_a_nonsense_limit_falls_back_instead_of_crashing(monkeypatch, caplog):
    monkeypatch.setenv("SILAH_MAX_REQUESTS_PER_MINUTE", "fast please")
    assert ratelimit._configured_limit() == ratelimit.DEFAULT_MAX_REQUESTS_PER_MINUTE
    assert "not a whole number" in caplog.text


def test_a_negative_limit_from_the_environment_disables_it(monkeypatch):
    monkeypatch.setenv("SILAH_MAX_REQUESTS_PER_MINUTE", "-1")
    assert ratelimit._configured_limit() == 0


# --------------------------------------------------------------------------- #
# The agents share one budget
# --------------------------------------------------------------------------- #


def test_all_three_agents_share_the_same_limiter_instance():
    import outreach_agent
    import product_agent
    import scoring

    assert scoring.LIMITER is ratelimit.LIMITER
    assert product_agent.LIMITER is ratelimit.LIMITER
    assert outreach_agent.LIMITER is ratelimit.LIMITER
