"""The rate limiter and its helpers (`cortex.limits`): a token bucket per
caller with costs and debt, a bounded table, and a log throttle. All with an
injected clock, so nothing here sleeps."""
import math
import random
import threading

import pytest

from cortex.limits import (MAX_RETRY_AFTER_S, LogThrottle, RateLimiter, ServerLimits,
                           client_key, retry_after_header)


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def test_a_bucket_serves_its_burst_then_refuses_then_refills():
    clock = Clock()
    limiter = RateLimiter(2.0, 3, clock=clock)
    assert [limiter.allow("a")[0] for _ in range(3)] == [True, True, True]
    ok, wait = limiter.allow("a")
    assert not ok and wait == pytest.approx(0.5)
    clock.now += 0.5
    assert limiter.allow("a") == (True, 0.0)
    assert not limiter.allow("a")[0]
    clock.now += 100                                     # never more than a burst
    assert [limiter.allow("a")[0] for _ in range(4)] == [True, True, True, False]


def test_callers_do_not_share_a_bucket():
    limiter = RateLimiter(1.0, 1, clock=Clock())
    assert limiter.allow("a")[0] and not limiter.allow("a")[0]
    assert limiter.allow("b")[0]


def test_waiting_exactly_the_retry_after_is_enough():
    # Float rounding: advancing by exactly the promised wait used to fall a
    # hair short of a whole token about half the time.
    rng = random.Random(5)
    for _ in range(3000):
        clock = Clock(rng.uniform(0, 1e6))
        limiter = RateLimiter(rng.uniform(0.01, 50), rng.uniform(1, 20), clock=clock)
        for _ in range(int(limiter.burst) + 1):
            limiter.allow("k")
        ok, wait = limiter.allow("k")
        if ok:
            continue
        clock.now += wait
        assert limiter.allow("k")[0], (limiter.per_s, limiter.burst, wait)


def test_a_batch_is_charged_its_size_and_leaves_debt_but_is_not_refused_for_ever():
    clock = Clock()
    limiter = RateLimiter(1.0, 5, clock=clock)
    assert limiter.allow("a", cost=16) == (True, 0.0)        # bigger than the burst: served once
    ok, wait = limiter.allow("a")
    assert not ok and wait == pytest.approx(12.0)             # 5 - 16 = -11; a whole token is 12 s away
    clock.now += wait
    assert limiter.allow("a")[0]


def test_no_request_is_charged_more_than_the_maximum():
    from cortex.limits import MAX_COST
    clock = Clock()
    limiter = RateLimiter(1.0, 5, clock=clock)
    assert limiter.allow("a", cost=10 ** 9) == (True, 0.0)
    ok, wait = limiter.allow("a")
    assert not ok and wait == pytest.approx(MAX_COST - 5 + 1)


def test_the_clock_is_read_inside_the_lock():
    # Read before it, a thread that stalls writes an older time over a newer one
    # and the gap is refilled twice.
    seen = []

    def clock():
        seen.append(limiter._lock.locked())
        return 1000.0

    limiter = RateLimiter(1.0, 2, clock=clock)
    limiter.allow("a")
    limiter.allow("a")
    assert seen == [True, True]


def test_a_refused_request_is_not_charged():
    clock = Clock()
    limiter = RateLimiter(1.0, 1, clock=clock)
    limiter.allow("a")
    for _ in range(100):
        assert not limiter.allow("a")[0]
    clock.now += 1.0
    assert limiter.allow("a")[0]


def test_the_wait_is_bounded():
    limiter = RateLimiter(0.00001, 1, clock=Clock())
    limiter.allow("a", cost=16)
    ok, wait = limiter.allow("a")
    assert MAX_RETRY_AFTER_S == 3600
    assert not ok and wait == 3600.0


@pytest.mark.parametrize("per_s,burst", [(0, None), (-1, None), (float("nan"), None),
                                         (float("inf"), None), (True, None), ("1", None),
                                         (1, 0), (1, 0.5), (1, float("nan")), (1, True),
                                         (200_000, None), (1, 2_000_000)])
def test_nonsense_settings_are_refused(per_s, burst):
    with pytest.raises(ValueError):
        RateLimiter(per_s, burst)


def test_the_default_burst_lets_a_slow_limit_through_a_handshake():
    assert RateLimiter(0.1).burst == 5
    assert RateLimiter(10).burst == 20


def test_sixteen_threads_cannot_get_more_than_the_burst():
    limiter = RateLimiter(1.0, 50, clock=Clock())            # a frozen clock: no refill
    admitted = []
    barrier = threading.Barrier(16)

    def hammer():
        barrier.wait()
        admitted.append(sum(limiter.allow("k")[0] for _ in range(2000)))

    threads = [threading.Thread(target=hammer) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(admitted) == 50


def test_the_table_is_bounded_and_keeps_a_busy_key():
    clock = Clock()
    limiter = RateLimiter(1.0, 2, clock=clock, max_keys=100)
    limiter.allow("hot", cost=2)                              # empties its bucket
    assert not limiter.allow("hot")[0]
    for i in range(500):
        clock.now += 0.001
        limiter.allow(f"cold-{i}")
        limiter.allow("hot")                                  # refused, but used: stays recent
    assert len(limiter) <= 100
    assert not limiter.allow("hot")[0]                        # its debt was not forgotten


def test_dropping_a_bucket_that_had_refilled_loses_nothing_and_is_not_counted():
    clock = Clock()
    limiter = RateLimiter(10.0, 2, clock=clock, max_keys=3)
    for key in "abc":
        limiter.allow(key)
    clock.now += 10                                           # everything has refilled
    for key in "def":
        limiter.allow(key)
    assert limiter.evicted_active == 0


def test_dropping_a_bucket_that_had_not_refilled_is_counted():
    limiter = RateLimiter(0.001, 1, clock=Clock(), max_keys=2)
    for key in "abc":
        limiter.allow(key)
    assert limiter.evicted_active == 1                     # a was dropped, and had not refilled


def test_ensure_keys_makes_room_for_every_known_principal():
    limiter = RateLimiter(1.0)
    limiter.ensure_keys(20_000)
    assert limiter.max_keys == 40_000
    limiter.ensure_keys(5)
    assert limiter.max_keys == 40_000


@pytest.mark.parametrize("address,key", [
    ("203.0.113.7", "203.0.113.7"),
    ("::ffff:203.0.113.7", "203.0.113.7"),
    ("2001:db8:1:2:aaaa:bbbb:cccc:dddd", "2001:db8:1:2::/64"),
    ("2001:db8:1:2:1111:2222:3333:4444", "2001:db8:1:2::/64"),
    ("fe80::1%eth0", "fe80::/64"),
    ("not an address", "not an address"),
])
def test_client_keys(address, key):
    assert client_key(address) == key


def test_a_hostile_key_is_cut_short():
    assert len(client_key("x" * 500)) == 64


@pytest.mark.parametrize("seconds,header", [(0.0, "1"), (0.2, "1"), (1.0, "1"), (1.01, "2"),
                                            (59.5, "60"), (10 ** 9, "3600")])
def test_retry_after_is_whole_seconds_rounded_up_and_bounded(seconds, header):
    assert retry_after_header(seconds) == header


def test_the_log_throttle_writes_one_line_per_interval_and_counts_the_rest():
    clock = Clock()
    throttle = LogThrottle(10.0, clock=clock)
    assert throttle.take("a") == 0
    assert [throttle.take("a") for _ in range(5)] == [None] * 5
    assert throttle.take("b") == 0                             # another key has its own line
    clock.now += 10
    assert throttle.take("a") == 5
    assert throttle.take("a") is None


def test_the_log_throttle_table_is_bounded():
    throttle = LogThrottle(10.0, clock=Clock(), max_keys=10)
    for i in range(100):
        throttle.take(i)
    assert len(throttle._state) == 10


def test_server_limits_validate_and_build_a_limiter():
    assert ServerLimits().limiter() is None
    limiter = ServerLimits(max_connections=8, rate_limit_per_s=2, rate_limit_burst=4).limiter(3)
    assert (limiter.per_s, limiter.burst) == (2.0, 4.0)
    for bad in ({"max_connections": -1}, {"max_connections": True}, {"max_connections": 2.5},
                {"rate_limit_burst": 3}, {"rate_limit_per_s": 0}, {"max_connections": 10 ** 7}):
        with pytest.raises(ValueError):
            ServerLimits(**bad)


def test_math_is_what_the_docs_say_about_debt():
    # The bucket of the batch test above: 5 tokens, a 16-message batch leaves -11,
    # and a whole token (1) is needed again: 12 seconds at 1/s.
    clock = Clock()
    limiter = RateLimiter(1.0, 5, clock=clock)
    limiter.allow("a", cost=16)
    ok, wait = limiter.allow("a")
    assert not ok and math.isclose(wait, 12.0, rel_tol=1e-9)
