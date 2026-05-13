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

    Interleaves match-list and detail scraping page by page so that the
    database and progress checkpoint are updated after every page rather
    than only at the end.

    Returns summary stats.
    """
    stats = {"pages_scraped": 0, "matches_found": 0, "matches_persisted": 0, "errors": 0}

    # Seed reference data
    async with get_session() as session:
        await seed_reference_data(session)

    # Get resume point
    start_page = (await get_progress("vlr_matches")) + 1
    page = start_page

    async with ScraperClient(VLR_BASE) as client:
        while True:
            if max_pages is not None and stats["pages_scraped"] >= max_pages:
                break

            # Scrape one page of match listings
            path = f"/matches/results/?page={page}"
            logger.info("Scraping match list page %d", page)
            try:
                html = await client.get(path)
            except RuntimeError:
                logger.error("Failed to fetch page %d after retries — stopping", page)
                break

            from predictproval.scraper.parsers import parse_match_list
            items = parse_match_list(html)
            if not items:
                logger.info("No matches on page %d — scraping complete", page)
                break

            stats["matches_found"] += len(items)
            logger.info("Page %d: %d matches found", page, len(items))

            # Scrape detail + persist for every match on this page
            for item in items:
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

            stats["pages_scraped"] += 1
            # Checkpoint after every page so status is always current
            await update_progress("vlr_matches", page)
            logger.info(
                "Progress: page %d done | persisted %d matches total",
                page, stats["matches_persisted"],
            )
            page += 1

    return stats


async def run_full_pipeline(max_pages: int | None = None) -> dict[str, int]:
    """Run the complete data pipeline (VLR + Liquipedia)."""
    vlr_stats = await run_vlr_pipeline(max_pages=max_pages)
    # Liquipedia pipeline would be added here
    return vlr_stats
