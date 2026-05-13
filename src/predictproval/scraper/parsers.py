"""HTML parsers for VLR.gg pages."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime

from bs4 import BeautifulSoup, Tag

logger = logging.getLogger(__name__)


# ── Data containers ────────────────────────────────────────────────────────────


@dataclass
class MatchListItem:
    vlr_match_id: int
    team_a_name: str
    team_b_name: str
    score_a: int
    score_b: int
    match_url: str
    event_name: str
    match_date_str: str  # raw date text, parsed later


@dataclass
class PlayerStatRow:
    player_name: str
    player_url: str
    team_name: str
    agents: list[str]
    rating: float | None
    acs: int | None
    adr: float | None
    kills: int | None
    deaths: int | None
    assists: int | None
    kast_pct: float | None
    first_kills: int | None
    first_deaths: int | None
    hs_pct: float | None


@dataclass
class MapData:
    map_number: int
    map_name: str
    team_a_score: int
    team_b_score: int
    team_a_rounds_atk: int
    team_a_rounds_def: int
    team_a_rounds_ot: int
    team_b_rounds_atk: int
    team_b_rounds_def: int
    team_b_rounds_ot: int
    pick_team_name: str | None  # None if decider
    player_stats: list[PlayerStatRow] = field(default_factory=list)


@dataclass
class VetoEntry:
    order: int
    team_name: str | None
    map_name: str
    action: str  # 'pick', 'ban', 'remaining'


@dataclass
class MatchDetail:
    vlr_match_id: int
    team_a_name: str
    team_a_url: str
    team_b_name: str
    team_b_url: str
    event_name: str
    event_url: str
    best_of: int
    score_a: int
    score_b: int
    match_date: datetime | None
    maps: list[MapData]
    vetoes: list[VetoEntry]


# ── Parsing helpers ────────────────────────────────────────────────────────────


def _safe_int(text: str | None) -> int | None:
    if not text:
        return None
    text = text.strip().replace(",", "")
    try:
        return int(text)
    except ValueError:
        return None


def _safe_float(text: str | None) -> float | None:
    if not text:
        return None
    text = text.strip().replace("%", "").replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def _extract_vlr_id(url: str) -> int:
    """Extract numeric ID from a VLR.gg URL like /123456/team-vs-team..."""
    match = re.search(r"/(\d+)", url)
    if match:
        return int(match.group(1))
    raise ValueError(f"Cannot extract VLR ID from: {url}")


# ── Match list parser (/matches/results) ───────────────────────────────────────


def parse_match_list(html: str) -> list[MatchListItem]:
    """Parse the /matches/results page to extract match links and basic info."""
    soup = BeautifulSoup(html, "lxml")
    results: list[MatchListItem] = []

    match_links = soup.select("a.wf-module-item.match-item")
    for link in match_links:
        href = link.get("href", "")
        if not href:
            continue

        try:
            vlr_match_id = _extract_vlr_id(str(href))
        except ValueError:
            continue

        teams = link.select(".match-item-vs-team-name .text-of")
        if len(teams) < 2:
            continue

        scores = link.select(".match-item-vs-team-score")
        score_a = _safe_int(scores[0].get_text()) if len(scores) > 0 else None
        score_b = _safe_int(scores[1].get_text()) if len(scores) > 1 else None

        event_el = link.select_one(".match-item-event")
        event_name = event_el.get_text(strip=True) if event_el else ""

        date_el = link.select_one(".match-item-date")
        date_str = date_el.get_text(strip=True) if date_el else ""

        if score_a is not None and score_b is not None:
            results.append(
                MatchListItem(
                    vlr_match_id=vlr_match_id,
                    team_a_name=teams[0].get_text(strip=True),
                    team_b_name=teams[1].get_text(strip=True),
                    score_a=score_a,
                    score_b=score_b,
                    match_url=str(href),
                    event_name=event_name,
                    match_date_str=date_str,
                )
            )

    return results


# ── Match detail parser (/MATCH_ID/...) ────────────────────────────────────────


def parse_match_detail(html: str, vlr_match_id: int) -> MatchDetail:
    """Parse an individual match page for scores, maps, player stats, vetoes."""
    soup = BeautifulSoup(html, "lxml")

    # Teams
    team_links = soup.select(".match-header-link")
    team_a_el = team_links[0] if len(team_links) > 0 else None
    team_b_el = team_links[1] if len(team_links) > 1 else None

    team_a_name = (
        team_a_el.select_one(".wf-title-med")
        if team_a_el
        else None
    )
    team_b_name = (
        team_b_el.select_one(".wf-title-med")
        if team_b_el
        else None
    )

    team_a_name_str = team_a_name.get_text(strip=True) if team_a_name else "Unknown"
    team_b_name_str = team_b_name.get_text(strip=True) if team_b_name else "Unknown"
    team_a_url = str(team_a_el.get("href", "")) if team_a_el else ""
    team_b_url = str(team_b_el.get("href", "")) if team_b_el else ""

    # Series score
    score_spans = soup.select(".match-header-vs-score .js-spoiler span")
    score_a = 0
    score_b = 0
    score_texts = [s.get_text(strip=True) for s in score_spans if s.get_text(strip=True).isdigit()]
    if len(score_texts) >= 2:
        score_a = int(score_texts[0])
        score_b = int(score_texts[1])

    # Best-of
    note_el = soup.select_one(".match-header-vs-note")
    best_of = 3
    if note_el:
        note_text = note_el.get_text(strip=True).upper()
        if "BO1" in note_text:
            best_of = 1
        elif "BO5" in note_text:
            best_of = 5

    # Event
    event_el = soup.select_one(".match-header-event a")
    event_name = ""
    event_url = ""
    if event_el:
        event_name_el = event_el.select_one("div:not(.match-header-event-series)")
        event_name = event_name_el.get_text(strip=True) if event_name_el else event_el.get_text(strip=True)
        event_url = str(event_el.get("href", ""))

    # Date
    date_el = soup.select_one(".moment-tz-convert")
    match_date = None
    if date_el:
        data_utc = date_el.get("data-utc-ts", "")
        if data_utc:
            try:
                match_date = datetime.fromisoformat(str(data_utc))
            except ValueError:
                pass

    # Map veto
    vetoes = _parse_vetoes(soup, team_a_name_str, team_b_name_str)

    # Maps and player stats
    maps = _parse_maps(soup, team_a_name_str, team_b_name_str)

    return MatchDetail(
        vlr_match_id=vlr_match_id,
        team_a_name=team_a_name_str,
        team_a_url=team_a_url,
        team_b_name=team_b_name_str,
        team_b_url=team_b_url,
        event_name=event_name,
        event_url=event_url,
        best_of=best_of,
        score_a=score_a,
        score_b=score_b,
        match_date=match_date,
        maps=maps,
        vetoes=vetoes,
    )


def _parse_vetoes(
    soup: BeautifulSoup, team_a: str, team_b: str
) -> list[VetoEntry]:
    """Parse map veto section."""
    vetoes: list[VetoEntry] = []
    veto_el = soup.select_one(".match-header-note")
    if not veto_el:
        return vetoes

    veto_text = veto_el.get_text(strip=True)
    # Patterns like: "EG pick Pearl; SEN pick Split; Fracture remains"
    parts = re.split(r"[;]", veto_text)
    for i, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue

        action = "remaining"
        team_name: str | None = None

        part_lower = part.lower()
        if "pick" in part_lower:
            action = "pick"
        elif "ban" in part_lower:
            action = "ban"
        elif "remains" in part_lower or "decider" in part_lower:
            action = "remaining"

        # Find which team
        if team_a.lower() in part_lower or _abbrev_match(team_a, part):
            team_name = team_a
        elif team_b.lower() in part_lower or _abbrev_match(team_b, part):
            team_name = team_b

        # Find map name
        map_name = _extract_map_name(part)
        if map_name:
            vetoes.append(VetoEntry(order=i + 1, team_name=team_name, map_name=map_name, action=action))

    return vetoes


def _abbrev_match(team_name: str, text: str) -> bool:
    """Check if a team abbreviation (e.g., 'SEN' for 'Sentinels') appears in text."""
    # Common 2-4 letter abbreviations
    words = text.split()
    abbrev = "".join(w[0] for w in team_name.split() if w).upper()
    return any(w.upper() == abbrev for w in words)


MAP_NAMES = {
    "bind", "haven", "split", "ascent", "icebox", "breeze",
    "fracture", "pearl", "lotus", "sunset", "abyss",
}


def _extract_map_name(text: str) -> str | None:
    """Find a known Valorant map name in text."""
    text_lower = text.lower()
    for m in MAP_NAMES:
        if m in text_lower:
            return m.capitalize()
    return None


def _parse_maps(
    soup: BeautifulSoup, team_a: str, team_b: str
) -> list[MapData]:
    """Parse per-map data from match detail page."""
    maps: list[MapData] = []

    # Each map is in a game container
    game_containers = soup.select(".vm-stats-game")
    for idx, container in enumerate(game_containers):
        # Skip the "all maps" summary (usually data-game-id="all")
        game_id = container.get("data-game-id", "")
        if str(game_id) == "all":
            continue

        map_number = len(maps) + 1

        # Map name
        map_header = container.select_one(".map")
        map_name = "Unknown"
        if map_header:
            map_name_el = map_header.select_one("span")
            if map_name_el:
                raw = map_name_el.get_text(strip=True)
                extracted = _extract_map_name(raw)
                if extracted:
                    map_name = extracted

        # Scores
        scores = container.select(".score")
        team_a_score = _safe_int(scores[0].get_text()) if len(scores) > 0 else 0
        team_b_score = _safe_int(scores[1].get_text()) if len(scores) > 1 else 0

        # Half scores (ATK/DEF/OT) — within .vlr-rounds elements
        half_scores = _parse_half_scores(container)

        # Pick team
        pick_team_name: str | None = None
        pick_el = container.select_one(".map-pick")
        if pick_el:
            pick_text = pick_el.get_text(strip=True).lower()
            if "pick" in pick_text:
                if team_a.lower() in pick_text or _abbrev_match(team_a, pick_text):
                    pick_team_name = team_a
                elif team_b.lower() in pick_text or _abbrev_match(team_b, pick_text):
                    pick_team_name = team_b

        # Player stats
        player_stats = _parse_player_stats(container, team_a, team_b)

        maps.append(
            MapData(
                map_number=map_number,
                map_name=map_name,
                team_a_score=team_a_score or 0,
                team_b_score=team_b_score or 0,
                team_a_rounds_atk=half_scores.get("a_atk", 0),
                team_a_rounds_def=half_scores.get("a_def", 0),
                team_a_rounds_ot=half_scores.get("a_ot", 0),
                team_b_rounds_atk=half_scores.get("b_atk", 0),
                team_b_rounds_def=half_scores.get("b_def", 0),
                team_b_rounds_ot=half_scores.get("b_ot", 0),
                pick_team_name=pick_team_name,
                player_stats=player_stats,
            )
        )

    return maps


def _parse_half_scores(container: Tag) -> dict[str, int]:
    """Extract ATK/DEF/OT round counts for both teams from a map container."""
    result = {"a_atk": 0, "a_def": 0, "a_ot": 0, "b_atk": 0, "b_def": 0, "b_ot": 0}

    # VLR structure: two .vlr-rounds elements per team showing half scores
    round_els = container.select(".vlr-rounds .mod-t, .vlr-rounds .mod-ct, .vlr-rounds .mod-ot")
    # This is fragile and depends on exact VLR DOM — use regex fallback
    score_text = container.get_text()
    # Look for patterns like "7;5" or "7 ; 5 ; 2" in half score areas
    half_pattern = re.findall(r"(\d+)\s*;\s*(\d+)(?:\s*;\s*(\d+))?", score_text)

    if len(half_pattern) >= 2:
        # Team A halves
        a_halves = half_pattern[0]
        result["a_atk"] = int(a_halves[0])
        result["a_def"] = int(a_halves[1])
        if a_halves[2]:
            result["a_ot"] = int(a_halves[2])

        # Team B halves
        b_halves = half_pattern[1]
        result["b_atk"] = int(b_halves[0])
        result["b_def"] = int(b_halves[1])
        if b_halves[2]:
            result["b_ot"] = int(b_halves[2])

    return result


def _parse_player_stats(
    container: Tag, team_a: str, team_b: str
) -> list[PlayerStatRow]:
    """Parse player stat tables from a map container."""
    stats: list[PlayerStatRow] = []

    tables = container.select("table.wf-table-inset")
    for table_idx, table in enumerate(tables):
        team_name = team_a if table_idx == 0 else team_b

        rows = table.select("tbody tr")
        for row in rows:
            player_el = row.select_one(".mod-player a")
            if not player_el:
                continue

            player_name_el = player_el.select_one(".text-of")
            player_name = player_name_el.get_text(strip=True) if player_name_el else ""
            player_url = str(player_el.get("href", ""))

            # Agents
            agent_els = row.select(".mod-agents img")
            agents = [str(img.get("title", img.get("alt", ""))).strip() for img in agent_els]
            agents = [a for a in agents if a]

            # Stats columns in order: Rating, ACS, K, D, A, +/-, KAST%, ADR, HS%, FK, FD, +/-
            stat_cells = row.select(".mod-stat .mod-both")
            if not stat_cells:
                stat_cells = row.select("td.mod-stat")

            cell_texts = []
            for cell in stat_cells:
                # Prefer the "mod-both" child for combined value
                both = cell.select_one(".mod-both")
                if both:
                    cell_texts.append(both.get_text(strip=True))
                else:
                    cell_texts.append(cell.get_text(strip=True))

            # Parse stats: typical order is Rating, ACS, K, D, A, KAST%, ADR, HS%, FK, FD
            # The exact order depends on VLR layout; use position-based parsing
            rating = _safe_float(cell_texts[0]) if len(cell_texts) > 0 else None
            acs = _safe_int(cell_texts[1]) if len(cell_texts) > 1 else None
            kills = _safe_int(cell_texts[2]) if len(cell_texts) > 2 else None
            deaths_raw = cell_texts[3] if len(cell_texts) > 3 else None
            # Deaths often wrapped in /slashes/ on VLR
            deaths = _safe_int(deaths_raw.strip("/") if deaths_raw else None)
            assists = _safe_int(cell_texts[4]) if len(cell_texts) > 4 else None
            # Skip +/- (cell 5)
            kast_pct = _safe_float(cell_texts[6]) if len(cell_texts) > 6 else None
            adr = _safe_float(cell_texts[7]) if len(cell_texts) > 7 else None
            hs_pct = _safe_float(cell_texts[8]) if len(cell_texts) > 8 else None
            first_kills = _safe_int(cell_texts[9]) if len(cell_texts) > 9 else None
            first_deaths = _safe_int(cell_texts[10]) if len(cell_texts) > 10 else None

            stats.append(
                PlayerStatRow(
                    player_name=player_name,
                    player_url=player_url,
                    team_name=team_name,
                    agents=agents,
                    rating=rating,
                    acs=acs,
                    adr=adr,
                    kills=kills,
                    deaths=deaths,
                    assists=assists,
                    kast_pct=kast_pct,
                    first_kills=first_kills,
                    first_deaths=first_deaths,
                    hs_pct=hs_pct,
                )
            )

    return stats


# ── Team page parser (/team/ID/name) ──────────────────────────────────────────


@dataclass
class TeamPageData:
    vlr_id: int
    name: str
    region: str | None
    roster: list[dict[str, str]]  # [{name, player_url, country}]


def parse_team_page(html: str, vlr_id: int) -> TeamPageData:
    """Parse a team page for roster and region info."""
    soup = BeautifulSoup(html, "lxml")

    name_el = soup.select_one(".team-header-name h1")
    name = name_el.get_text(strip=True) if name_el else "Unknown"

    region_el = soup.select_one(".team-header-country")
    region = region_el.get_text(strip=True) if region_el else None

    roster: list[dict[str, str]] = []
    player_els = soup.select(".team-roster-item a")
    for p in player_els:
        p_name_el = p.select_one(".team-roster-item-name-alias")
        p_name = p_name_el.get_text(strip=True) if p_name_el else ""
        p_url = str(p.get("href", ""))
        p_country_el = p.select_one(".team-roster-item-name-real")
        p_country = p_country_el.get_text(strip=True) if p_country_el else ""

        if p_name:
            roster.append({"name": p_name, "player_url": p_url, "country": p_country})

    return TeamPageData(vlr_id=vlr_id, name=name, region=region, roster=roster)
