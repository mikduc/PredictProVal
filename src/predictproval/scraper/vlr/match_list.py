"""Scrape the /matches/results paginated list from VLR.gg."""

from __future__ import annotations

import logging

from predictproval.scraper.client import ScraperClient
from predictproval.scraper.parsers import MatchListItem, parse_match_list

logger = logging.getLogger(__name__)


async def scrape_match_list(
    client: ScraperClient,
    start_page: int = 1,
    max_pages: int | None = None,
) -> list[MatchListItem]:
    """Scrape match result pages and yield all MatchListItems."""
    all_items: list[MatchListItem] = []
    page = start_page
    pages_scraped = 0

    while True:
        if max_pages is not None and pages_scraped >= max_pages:
            break

        path = f"/matches/results/?page={page}"
        logger.info("Scraping match list page %d", page)

        try:
            html = await client.get(path)
        except RuntimeError:
            logger.error("Failed to scrape page %d after retries", page)
            break

        items = parse_match_list(html)
        if not items:
            logger.info("No matches found on page %d — stopping", page)
            break

        all_items.extend(items)
        logger.info("Page %d: found %d matches (total: %d)", page, len(items), len(all_items))

        page += 1
        pages_scraped += 1

    return all_items
