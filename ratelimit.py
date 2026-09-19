"""One shared rate limiter for every OpenAI call in the pipeline.

All three agents call the same API with the same key, so the limit that
matters is the total across them, not one per agent. They share the single
``LIMITER`` below.

The rule is deliberately the simplest one that maps to how APIs actually
publish their limits: **no more than N requests in any 60-second window.**
``acquire()`` records the current request if there is room, and otherwise
sleeps exactly until the oldest one leaves the window. There is no token
maths and no background thread to reason about.

That shape matters for cost: a run makes about 22 calls, well under the
default of 60, so nothing waits at all. Throttling only begins on a run big
enough to actually risk a 429, which is the point.

Set the limit with ``SILAH_MAX_REQUESTS_PER_MINUTE``. Set it to ``0`` to
disable waiting entirely, which is what the test suite does so it stays fast.

Rate limiting is not a substitute for retry: a limiter stops us sending too
fast, and the ``tenacity`` retry on each call site handles the 429 that
arrives anyway when someone else shares the key. The two work together.
"""

import logging
import os
import threading
import time
from collections import deque

logger = logging.getLogger("silah.ratelimit")

DEFAULT_MAX_REQUESTS_PER_MINUTE = 60
WINDOW_SECONDS = 60.0


def _configured_limit() -> int:
    """``SILAH_MAX_REQUESTS_PER_MINUTE``, or the default when unset or unusable."""
    raw = os.getenv("SILAH_MAX_REQUESTS_PER_MINUTE", "").strip()
    if not raw:
        return DEFAULT_MAX_REQUESTS_PER_MINUTE
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "SILAH_MAX_REQUESTS_PER_MINUTE=%r is not a whole number; using %d",
            raw, DEFAULT_MAX_REQUESTS_PER_MINUTE,
        )
        return DEFAULT_MAX_REQUESTS_PER_MINUTE
    if value < 0:
        logger.warning("SILAH_MAX_REQUESTS_PER_MINUTE=%d is negative; using 0 (no limit)", value)
        return 0
    return value


class RateLimiter:
    """At most ``max_per_minute`` calls to ``acquire()`` in any 60-second window.

    Thread-safe: Stage 2 runs its calls on a thread pool, so several threads
    reach ``acquire()`` at once. The sleep happens outside the lock, so a
    waiting thread never blocks the others from checking.

    ``clock`` and ``sleep`` are injectable so the tests can drive it with a
    fake clock instead of really waiting.
    """

    def __init__(self, max_per_minute: int, clock=time.monotonic, sleep=time.sleep):
        self.max_per_minute = max(0, int(max_per_minute))
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._recent: deque = deque()  # timestamps inside the current window

    @property
    def enabled(self) -> bool:
        return self.max_per_minute > 0

    def acquire(self) -> float:
        """Take a slot, waiting if the window is full. Returns seconds waited."""
        if not self.enabled:
            return 0.0

        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                cutoff = now - WINDOW_SECONDS
                while self._recent and self._recent[0] <= cutoff:
                    self._recent.popleft()

                if len(self._recent) < self.max_per_minute:
                    self._recent.append(now)
                    return waited

                # Full: the oldest call leaves the window this far from now.
                wait_for = self._recent[0] - cutoff

            logger.info(
                "rate limit reached (%d/min); waiting %.1fs for a slot",
                self.max_per_minute, wait_for,
            )
            self._sleep(wait_for)
            waited += wait_for

    def reset(self) -> None:
        """Forget the current window. For tests and long-lived processes."""
        with self._lock:
            self._recent.clear()


# The shared instance. Import this, do not build your own, or the agents stop
# sharing one budget.
LIMITER = RateLimiter(_configured_limit())
