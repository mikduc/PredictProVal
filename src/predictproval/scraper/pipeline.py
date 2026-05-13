"""Orchestrate the full scraping pipeline."""

from __future__ import annotations

import asyncio
import logging

from sqlalchemy import select

from predictproval.db.models import ScrapeProgress
from predictproval.db.seed import seed_reference_data
from predictproval.db.session import get_session
from predictproval.scraper.client import ScraperClient, VLR_BASE
from predictproval.scraper.vlr.match_detail import scrape_match_detail
from predictproval.scraper.vlr.match_list import scrape_match_list
from predictproval.scraper.vlr.persist import persist_match

logger = logging.getLogger(__name__)


async def get_progress(source: str) -> int:
    """Get last scraped page for a given source."""
    async with get_session() as session:
        result = await session.execute(
            select(ScrapeProgress).where(ScrapeProgress.source == source)
        )
        progress = result.scalar_one_or_none()
        return progress.last_page if progress else 0


async def update_progress(source: str, page: int) -> None:
    """Update scraping progress checkpoint."""
    async with get_session() as session:
        result = await session.execute(
            select(ScrapeProgress).where(ScrapeProgress.source == source)
        )
        progress = result.scalar_one_or_none()
        if progress:
            progress.last_page = page
        else:
            session.add(ScrapeProgress(source=source, last_page=page))


async def run_vlr_pipeline(max_pages: int | None = None) -> dict[str, int]:
    """Run the full VLR.gg scraping pipeline.

    1. Seed reference data (agents, maps)
    2. Scrape match list pages
    3. For each match, scrape detail page and persist

    Returns summary stats.
    """
    stats = {"pages_scraped": 0, "matches_found": 0, "matches_persisted": 0, "errors": 0}

    # Seed reference data
    async with get_session() as session:
        await seed_reference_data(session)

    # Get resume point
    start_page = (await get_progress("vlr_matches")) + 1

    async with ScraperClient(VLR_BASE) as client:
        # Phase 1: get match list
        match_items = await scrape_match_list(client, start_page=start_page, max_pages=max_pages)
        stats["matches_found"] = len(match_items)

        # Phase 2: scrape each match detail and persist
        for item in match_items:
            detail = await scrape_match_detail(
                client,
                match_url=item.match_url,
                vlr_match_id=item.vlr_match_id,
            )

            if detail is None:
                stats["errors"] += 1
                continue

            try:
                async with get_session() as session:
                    match = await persist_match(session, detail)
                    if match:
                        stats["matches_persisted"] += 1
            except Exception:
                logger.exception("Failed to persist match %d", item.vlr_match_id)
                stats["errors"] += 1

    # Update progress checkpoint
    if max_pages:
        await update_progress("vlr_matches", start_page + (max_pages - 1))

    return stats


async def run_full_pipeline(max_pages: int | None = None) -> dict[str, int]:
    """Run the complete data pipeline (VLR + Liquipedia)."""
    vlr_stats = await run_vlr_pipeline(max_pages=max_pages)
    # Liquipedia pipeline would be added here
    return vlr_stats
