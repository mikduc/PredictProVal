"""Scrape roster history from Liquipedia Valorant team pages."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime

from bs4 import BeautifulSoup

from predictproval.scraper.client import ScraperClient

logger = logging.getLogger(__name__)


@dataclass
class RosterChange:
    player_name: str
    joined_date: date | None
    left_date: date | None
    role: str | None
    team_name: str


def parse_roster_history(html: str, team_name: str) -> list[RosterChange]:
    """Parse roster changes from a Liquipedia team page."""
    soup = BeautifulSoup(html, "lxml")
    changes: list[RosterChange] = []

    # Liquipedia roster tables are under "Roster" or "Player Roster" headings
    # with wikitables listing join/leave dates
    roster_tables = soup.select(".roster-card, .wikitable")

    for table in roster_tables:
        rows = table.select("tr")
        for row in rows:
            cells = row.select("td")
            if len(cells) < 2:
                continue

            # Try to extract player name from the row
            player_link = row.select_one("a")
            if not player_link:
                continue

            player_name = player_link.get_text(strip=True)
            if not player_name or len(player_name) > 50:
                continue

            # Try to extract dates from the row text
            row_text = row.get_text()
            dates = re.findall(r"(\d{4}-\d{2}-\d{2})", row_text)

            joined = None
            left = None
            if dates:
                try:
                    joined = datetime.strptime(dates[0], "%Y-%m-%d").date()
                except ValueError:
                    pass
                if len(dates) > 1:
                    try:
                        left = datetime.strptime(dates[1], "%Y-%m-%d").date()
                    except ValueError:
                        pass

            # Role detection
            role = None
            role_cell = row.select_one(".roster-card-role, .role")
            if role_cell:
                role = role_cell.get_text(strip=True).lower()

            changes.append(
                RosterChange(
                    player_name=player_name,
                    joined_date=joined,
                    left_date=left,
                    role=role,
                    team_name=team_name,
                )
            )

    return changes


async def scrape_roster_history(
    client: ScraperClient,
    team_slug: str,
    team_name: str,
) -> list[RosterChange]:
    """Scrape roster history for a team from Liquipedia."""
    path = f"/valorant/{team_slug}"
    logger.info("Scraping Liquipedia roster for %s", team_name)

    try:
        html = await client.get(path)
    except RuntimeError:
        logger.error("Failed to scrape Liquipedia page for %s", team_name)
        return []

    try:
        return parse_roster_history(html, team_name)
    except Exception:
        logger.exception("Failed to parse Liquipedia page for %s", team_name)
        return []
