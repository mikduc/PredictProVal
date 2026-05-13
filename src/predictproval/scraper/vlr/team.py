"""Scrape team pages from VLR.gg."""

from __future__ import annotations

import logging

from predictproval.scraper.client import ScraperClient
from predictproval.scraper.parsers import TeamPageData, parse_team_page

logger = logging.getLogger(__name__)


async def scrape_team_page(
    client: ScraperClient,
    team_url: str,
    vlr_team_id: int,
) -> TeamPageData | None:
    """Scrape a VLR.gg team page for roster and region."""
    logger.info("Scraping team page: %s (id=%d)", team_url, vlr_team_id)

    try:
        html = await client.get(team_url)
    except RuntimeError:
        logger.error("Failed to scrape team %d", vlr_team_id)
        return None

    try:
        return parse_team_page(html, vlr_team_id)
    except Exception:
        logger.exception("Failed to parse team %d", vlr_team_id)
        return None
