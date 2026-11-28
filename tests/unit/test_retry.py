"""Full-jitter backoff and the retry decision."""

import random

import pytest

from taskflow.core.retry import backoff_ceiling, backoff_delay, should_retry
from taskflow.models import RetryPolicy

POLICY = RetryPolicy(max_attempts=10, base_delay=5.0, max_delay=300.0)


def delays(seed: int, policy: RetryPolicy = POLICY, attempts: int = 10) -> list[float]:
    rng = random.Random(seed)
    return [backoff_delay(policy, attempt, rng) for attempt in range(attempts)]


def test_ceiling_doubles_until_capped() -> None:
    ceilings = [backoff_ceiling(POLICY, a) for a in range(8)]

    assert ceilings == [5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 300.0, 300.0]


def test_huge_attempt_does_not_overflow() -> None:
    assert backoff_ceiling(POLICY, 5000) == 300.0


def test_negative_attempt_is_rejected() -> None:
    with pytest.raises(ValueError, match="attempt"):
        backoff_ceiling(POLICY, -1)


@pytest.mark.parametrize("seed", range(20))
def test_delays_stay_within_window(seed: int) -> None:
    for attempt, delay in enumerate(delays(seed)):
        assert 0 <= delay <= backoff_ceiling(POLICY, attempt) <= POLICY.max_delay


def test_delays_are_reproducible_with_fixed_seed() -> None:
    assert delays(42) == delays(42)


def test_different_seeds_give_different_delays() -> None:
    assert delays(1) != delays(2)


def test_delays_are_spread_over_the_whole_window() -> None:
    # Full jitter, not "base + small noise": the window [0, 300] is covered evenly.
    rng = random.Random(0)
    samples = [backoff_delay(POLICY, 9, rng) for _ in range(2000)]

    assert min(samples) < 15
    assert max(samples) > 285
    assert 130 < sum(samples) / len(samples) < 170


def test_max_delay_equal_to_base_keeps_delays_bounded() -> None:
    flat = RetryPolicy(base_delay=7.0, max_delay=7.0)

    assert all(d <= 7.0 for d in delays(3, flat))


@pytest.mark.parametrize(
    ("attempts_made", "retryable", "expected"),
    [
        (1, True, True),
        (2, True, True),
        (3, True, False),  # max_attempts=3 counts the first run too
        (4, True, False),
        (1, False, False),
    ],
)
def test_should_retry(attempts_made: int, retryable: bool, expected: bool) -> None:
    policy = RetryPolicy(max_attempts=3)

    assert should_retry(policy, attempts_made, retryable=retryable) is expected
