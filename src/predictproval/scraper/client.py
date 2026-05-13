"""HTTP client wrapper with rate limiting and retry logic."""

from __future__ import annotations

import logging

import httpx

from predictproval.scraper.rate_limiter import RateLimiter, random_user_agent

logger = logging.getLogger(__name__)

VLR_BASE = "https://www.vlr.gg"
LIQUIPEDIA_BASE = "https://liquipedia.net"


class ScraperClient:
    """Async HTTP client with rate-limiting, retries, and rotating user agents."""

    def __init__(self, base_url: str, rate_limiter: RateLimiter | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.rate_limiter = rate_limiter or RateLimiter()
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> ScraperClient:
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(30.0),
            follow_redirects=True,
            headers={"Accept-Language": "en-US,en;q=0.9"},
        )
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._client:
            await self._client.aclose()

    async def get(self, path: str) -> str:
        """Fetch a page with rate limiting and retry on transient errors."""
        assert self._client is not None, "Use 'async with ScraperClient(...)' context"

        while not self.rate_limiter.should_abort:
            await self.rate_limiter.wait()

            try:
                resp = await self._client.get(
                    path,
                    headers={"User-Agent": random_user_agent()},
                )
                if resp.status_code == 200:
                    self.rate_limiter.record_success()
                    return resp.text
                elif resp.status_code in (429, 503):
                    logger.warning("HTTP %d on %s — backing off", resp.status_code, path)
                    self.rate_limiter.record_error()
                else:
                    logger.error("HTTP %d on %s", resp.status_code, path)
                    self.rate_limiter.record_error()
            except httpx.TransportError as e:
                logger.error("Transport error on %s: %s", path, e)
                self.rate_limiter.record_error()

        raise RuntimeError(f"Max retries exceeded for {path}")
