"""Persist scraped VLR.gg data into the database."""

from __future__ import annotations

import logging
from datetime import date as date_type

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from predictproval.db.models import (
    Agent,
    Event,
    EventTier,
    Map,
    MapResult,
    MapVeto,
    Match,
    Player,
    PlayerMapStats,
    RosterPeriod,
    Team,
    VetoAction,
)
from predictproval.scraper.parsers import MatchDetail, _extract_vlr_id

logger = logging.getLogger(__name__)


async def _get_or_create_team(session: AsyncSession, name: str, vlr_url: str) -> Team:
    """Upsert a team by vlr_id extracted from URL."""
    try:
        vlr_id = _extract_vlr_id(vlr_url)
    except ValueError:
        vlr_id = abs(hash(name)) % (10**9)

    result = await session.execute(select(Team).where(Team.vlr_id == vlr_id))
    team = result.scalar_one_or_none()
    if team:
        return team

    team = Team(vlr_id=vlr_id, name=name)
    session.add(team)
    await session.flush()
    return team


async def _get_or_create_player(session: AsyncSession, name: str, vlr_url: str) -> Player:
    """Upsert a player by vlr_id from URL."""
    try:
        vlr_id = _extract_vlr_id(vlr_url)
    except ValueError:
        vlr_id = abs(hash(name)) % (10**9)

    result = await session.execute(select(Player).where(Player.vlr_id == vlr_id))
    player = result.scalar_one_or_none()
    if player:
        return player

    player = Player(vlr_id=vlr_id, ign=name)
    session.add(player)
    await session.flush()
    return player


# VLR.gg uses different names/codenames for some agents
_AGENT_ALIASES: dict[str, str] = {
    "kayo": "KAY/O",
    "kay/o": "KAY/O",
    "nano": "Neon",
    "sprinter": "Neon",
    "stealth": "Yoru",
}


async def _get_agent_by_name(session: AsyncSession, name: str) -> Agent | None:
    """Look up an agent by name (case-insensitive), resolving VLR.gg aliases."""
    normalised = name.strip()
    canonical = _AGENT_ALIASES.get(normalised.lower(), normalised)
    result = await session.execute(
        select(Agent).where(Agent.name.ilike(canonical))
    )
    return result.scalar_one_or_none()


async def _get_map_by_name(session: AsyncSession, name: str) -> Map | None:
    result = await session.execute(
        select(Map).where(Map.name.ilike(name.strip()))
    )
    return result.scalar_one_or_none()


def _classify_event_tier(event_name: str) -> EventTier:
    """Heuristic event tier classification from event name."""
    name_lower = event_name.lower()
    if any(kw in name_lower for kw in ["champions", "masters", "vct 20", "esports world cup"]):
        return EventTier.vct_international
    elif "challengers" in name_lower:
        return EventTier.vct_challengers
    elif "game changers" in name_lower:
        return EventTier.game_changers
    return EventTier.tier3


async def _get_or_create_event(
    session: AsyncSession, event_name: str, event_url: str
) -> Event | None:
    if not event_name:
        return None

    try:
        vlr_event_id = _extract_vlr_id(event_url)
    except ValueError:
        vlr_event_id = abs(hash(event_name)) % (10**9)

    result = await session.execute(select(Event).where(Event.vlr_event_id == vlr_event_id))
    event = result.scalar_one_or_none()
    if event:
        return event

    event = Event(
        vlr_event_id=vlr_event_id,
        name=event_name,
        tier=_classify_event_tier(event_name),
    )
    session.add(event)
    await session.flush()
    return event


async def persist_match(session: AsyncSession, detail: MatchDetail) -> Match | None:
    """Persist a fully parsed MatchDetail into the database. Returns the Match or None."""
    # Check if already stored
    existing = await session.execute(
        select(Match).where(Match.vlr_match_id == detail.vlr_match_id)
    )
    if existing.scalar_one_or_none():
        logger.debug("Match %d already in DB — skipping", detail.vlr_match_id)
        return None

    # Teams
    team_a = await _get_or_create_team(session, detail.team_a_name, detail.team_a_url)
    team_b = await _get_or_create_team(session, detail.team_b_name, detail.team_b_url)

    # Event
    event = await _get_or_create_event(session, detail.event_name, detail.event_url)

    # Winner
    winner_id = None
    if detail.score_a > detail.score_b:
        winner_id = team_a.team_id
    elif detail.score_b > detail.score_a:
        winner_id = team_b.team_id

    match = Match(
        vlr_match_id=detail.vlr_match_id,
        event_id=event.event_id if event else None,
        team_a_id=team_a.team_id,
        team_b_id=team_b.team_id,
        best_of=detail.best_of,
        score_a=detail.score_a,
        score_b=detail.score_b,
        winner_id=winner_id,
        match_date=detail.match_date or None,
    )
    session.add(match)
    await session.flush()

    # Map vetoes
    for veto in detail.vetoes:
        veto_team_id = None
        if veto.team_name:
            veto_team = team_a if veto.team_name == detail.team_a_name else team_b
            veto_team_id = veto_team.team_id

        veto_map = await _get_map_by_name(session, veto.map_name)
        if not veto_map:
            continue

        session.add(
            MapVeto(
                match_id=match.match_id,
                veto_order=veto.order,
                team_id=veto_team_id,
                map_id=veto_map.map_id,
                action=VetoAction(veto.action),
            )
        )

    # Maps and player stats
    for map_data in detail.maps:
        game_map = await _get_map_by_name(session, map_data.map_name)
        if not game_map:
            logger.warning("Unknown map '%s' in match %d", map_data.map_name, detail.vlr_match_id)
            continue

        pick_team_id = None
        if map_data.pick_team_name:
            pick_team = team_a if map_data.pick_team_name == detail.team_a_name else team_b
            pick_team_id = pick_team.team_id

        # Determine map winner
        map_winner_id = None
        if map_data.team_a_score > map_data.team_b_score:
            map_winner_id = team_a.team_id
        elif map_data.team_b_score > map_data.team_a_score:
            map_winner_id = team_b.team_id

        map_result = MapResult(
            match_id=match.match_id,
            map_id=game_map.map_id,
            map_number=map_data.map_number,
            pick_team_id=pick_team_id,
            team_a_rounds_atk=map_data.team_a_rounds_atk,
            team_a_rounds_def=map_data.team_a_rounds_def,
            team_a_rounds_ot=map_data.team_a_rounds_ot,
            team_b_rounds_atk=map_data.team_b_rounds_atk,
            team_b_rounds_def=map_data.team_b_rounds_def,
            team_b_rounds_ot=map_data.team_b_rounds_ot,
            team_a_score=map_data.team_a_score,
            team_b_score=map_data.team_b_score,
            winner_id=map_winner_id,
        )
        session.add(map_result)
        await session.flush()

        # Player stats
        for pstat in map_data.player_stats:
            player = await _get_or_create_player(session, pstat.player_name, pstat.player_url)
            stat_team = team_a if pstat.team_name == detail.team_a_name else team_b

            # Use first agent listed
            agent = None
            for agent_name in pstat.agents:
                agent = await _get_agent_by_name(session, agent_name)
                if agent:
                    break

            if not agent:
                logger.warning(
                    "No matching agent for %s in match %d (agents: %s)",
                    pstat.player_name,
                    detail.vlr_match_id,
                    pstat.agents,
                )
                continue

            session.add(
                PlayerMapStats(
                    map_result_id=map_result.map_result_id,
                    player_id=player.player_id,
                    team_id=stat_team.team_id,
                    agent_id=agent.agent_id,
                    rating=pstat.rating,
                    acs=pstat.acs,
                    adr=pstat.adr,
                    kills=pstat.kills,
                    deaths=pstat.deaths,
                    assists=pstat.assists,
                    kast_pct=pstat.kast_pct,
                    first_kills=pstat.first_kills,
                    first_deaths=pstat.first_deaths,
                    hs_pct=pstat.hs_pct,
                )
            )

    await session.flush()
    logger.info(
        "Persisted match %d: %s %d-%d %s (%d maps)",
        detail.vlr_match_id,
        detail.team_a_name,
        detail.score_a,
        detail.score_b,
        detail.team_b_name,
        len(detail.maps),
    )
    return match
