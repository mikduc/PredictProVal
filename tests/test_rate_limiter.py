"""Tests for the rate limiter."""

import asyncio

import pytest

from predictproval.scraper.rate_limiter import RateLimiter, random_user_agent


class TestRateLimiter:
    def test_initial_state(self):
        rl = RateLimiter(delay_min=0.01, delay_max=0.02)
        assert not rl.should_abort
        assert rl._consecutive_errors == 0

    def test_error_tracking(self):
        rl = RateLimiter()
        rl.record_error()
        assert rl._consecutive_errors == 1
        rl.record_success()
        assert rl._consecutive_errors == 0

    def test_abort_after_max_retries(self):
        rl = RateLimiter()
        for _ in range(10):
            rl.record_error()
        assert rl.should_abort

    def test_random_user_agent(self):
        ua = random_user_agent()
        assert isinstance(ua, str)
        assert "Mozilla" in ua
