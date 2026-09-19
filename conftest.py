"""Shared pytest setup for the whole suite.

The suite is offline by design: every external call (the OpenAI calls, the
embedding model, SMTP) is faked in the individual test modules. This file
covers the one cross-cutting concern - the shared rate limiter - so no test
can ever sleep on it.

Most tests already replace the functions the limiter sits inside, so it is
not reached anyway. Disabling it here makes that a guarantee rather than a
coincidence, and keeps a future call site from silently adding minutes to a
test run. test_ratelimit.py builds its own limiters with a fake clock, so it
is unaffected.
"""

import pytest

import ratelimit


@pytest.fixture(autouse=True)
def no_rate_limiting():
    """Disable the shared limiter for every test, then restore it."""
    original = ratelimit.LIMITER.max_per_minute
    ratelimit.LIMITER.max_per_minute = 0  # 0 means "no limit, never wait"
    ratelimit.LIMITER.reset()
    yield
    ratelimit.LIMITER.max_per_minute = original
    ratelimit.LIMITER.reset()
