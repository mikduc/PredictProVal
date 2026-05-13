"""Scrape individual match detail pages from VLR.gg."""

from __future__ import annotations

import logging

from predictproval.scraper.client import ScraperClient
from predictproval.scraper.parsers import MatchDetail, parse_match_detail

logger = logging.getLogger(__name__)


async def scrape_match_detail(
    client: ScraperClient,
    match_url: str,
    vlr_match_id: int,
) -> MatchDetail | None:
    """Scrape a single match detail page."""
    logger.info("Scraping match detail: %s", match_url)

    try:
        html = await client.get(match_url)
    except RuntimeError:
        logger.error("Failed to scrape match %d after retries", vlr_match_id)
        return None

    try:
        return parse_match_detail(html, vlr_match_id)
    except Exception:
        logger.exception("Failed to parse match %d", vlr_match_id)
        return None
