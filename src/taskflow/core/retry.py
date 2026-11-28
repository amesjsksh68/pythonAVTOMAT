"""Retry decisions and backoff delays.

Full jitter (AWS Architecture Blog, "Exponential Backoff And Jitter"): the delay is
drawn uniformly from ``[0, min(max_delay, base_delay * 2**attempt)]``. Plain
exponential backoff makes every client that failed at the same moment (the API went
down for everyone) retry at the same moment too, hitting the recovering service in
synchronized waves. Spreading over the whole window breaks the waves up while keeping
the *average* wait growing exponentially.

``rng`` is passed in rather than using the ``random`` module directly: with a seeded
``random.Random`` the delays are reproducible in tests.
"""

from __future__ import annotations

import random

from taskflow.models import RetryPolicy

# 2**1024 overflows a float. Long before that the window is capped by max_delay anyway,
# so beyond this exponent the computation is skipped instead of risking OverflowError.
_MAX_EXPONENT = 64


def backoff_ceiling(policy: RetryPolicy, attempt: int) -> float:
    """Upper bound of the jitter window before retry number ``attempt`` (0-based)."""
    if attempt < 0:
        raise ValueError(f"attempt must be >= 0, got {attempt}")
    if attempt >= _MAX_EXPONENT:
        return policy.max_delay
    return min(policy.max_delay, policy.base_delay * 2.0**attempt)


def backoff_delay(policy: RetryPolicy, attempt: int, rng: random.Random) -> float:
    """Seconds to wait before retry number ``attempt`` (0 for the first retry). O(1).

    Always within ``[0, policy.max_delay]``.
    """
    return rng.uniform(0, backoff_ceiling(policy, attempt))


def should_retry(policy: RetryPolicy, attempts_made: int, *, retryable: bool) -> bool:
    """Whether a run that failed on attempt ``attempts_made`` (1-based) gets another one.

    ``max_attempts`` counts *all* runs, the first included: 3 means one run + 2 retries.
    """
    return retryable and attempts_made < policy.max_attempts
