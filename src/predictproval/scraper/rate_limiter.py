"""Adaptive rate limiter with exponential backoff and jitter."""

from __future__ import annotations

import asyncio
import logging
import random

from predictproval.config import settings

logger = logging.getLogger(__name__)


class RateLimiter:
    """Per-domain async rate limiter with polite delays and backoff."""

    def __init__(
        self,
        delay_min: float = settings.scrape_delay_min,
        delay_max: float = settings.scrape_delay_max,
        backoff_base: float = settings.scrape_backoff_base,
        max_backoff: float = 300.0,
    ) -> None:
        self._delay_min = delay_min
        self._delay_max = delay_max
        self._backoff_base = backoff_base
        self._max_backoff = max_backoff
        self._consecutive_errors = 0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        """Wait the appropriate delay before the next request."""
        async with self._lock:
            if self._consecutive_errors > 0:
                backoff = min(
                    self._backoff_base * (2 ** (self._consecutive_errors - 1)),
                    self._max_backoff,
                )
                jitter = random.uniform(0, backoff * 0.3)
                delay = backoff + jitter
                logger.warning(
                    "Backoff: waiting %.1fs (consecutive errors: %d)",
                    delay,
                    self._consecutive_errors,
                )
            else:
                delay = random.uniform(self._delay_min, self._delay_max)

            await asyncio.sleep(delay)

    def record_success(self) -> None:
        self._consecutive_errors = 0

    def record_error(self) -> None:
        self._consecutive_errors += 1
        logger.warning("Rate limiter error count: %d", self._consecutive_errors)

    @property
    def should_abort(self) -> bool:
        return self._consecutive_errors >= settings.scrape_max_retries


USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:127.0) Gecko/20100101 Firefox/127.0",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 Edg/124.0.0.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:127.0) Gecko/20100101 Firefox/127.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
]


def random_user_agent() -> str:
    return random.choice(USER_AGENTS)
