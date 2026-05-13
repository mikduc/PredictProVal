"""Scrape Valorant patch history from Liquipedia."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime

from bs4 import BeautifulSoup

from predictproval.scraper.client import ScraperClient

logger = logging.getLogger(__name__)


@dataclass
class PatchInfo:
    version: str
    release_date: date | None
    description: str


def parse_patches_page(html: str) -> list[PatchInfo]:
    """Parse the Liquipedia Valorant patches page."""
    soup = BeautifulSoup(html, "lxml")
    patches: list[PatchInfo] = []

    # Liquipedia typically lists patches in tables or headings
    # Look for version patterns like "Patch 10.0" or "Version 10.0"
    rows = soup.select(".wikitable tr, .patches-table tr")

    for row in rows:
        cells = row.select("td")
        if len(cells) < 2:
            continue

        # Version from first cell
        version_text = cells[0].get_text(strip=True)
        version_match = re.search(r"(\d+\.\d+(?:\.\d+)?)", version_text)
        if not version_match:
            continue

        version = version_match.group(1)

        # Date from second cell
        date_text = cells[1].get_text(strip=True)
        release_date = None
        date_match = re.search(r"(\d{4}-\d{2}-\d{2})", date_text)
        if date_match:
            try:
                release_date = datetime.strptime(date_match.group(1), "%Y-%m-%d").date()
            except ValueError:
                pass

        # Description / changes from remaining cells
        description = " ".join(c.get_text(strip=True) for c in cells[2:])

        patches.append(PatchInfo(version=version, release_date=release_date, description=description))

    return patches


async def scrape_patches(client: ScraperClient) -> list[PatchInfo]:
    """Scrape Valorant patch list from Liquipedia."""
    path = "/valorant/Patches"
    logger.info("Scraping Liquipedia patches page")

    try:
        html = await client.get(path)
    except RuntimeError:
        logger.error("Failed to scrape Liquipedia patches")
        return []

    try:
        return parse_patches_page(html)
    except Exception:
        logger.exception("Failed to parse Liquipedia patches")
        return []
