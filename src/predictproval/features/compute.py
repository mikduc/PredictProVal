"""Compute the complete feature vector for a match/map prediction."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

from sqlalchemy import and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from predictproval.db.models import (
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
from predictproval.features.time_decay import (
    compute_form_trend,
    compute_roster_stability,
    compute_time_decayed_stat,
    compute_time_decayed_winrate,
)

logger = logging.getLogger(__name__)

# Event tier weights for feature engineering
TIER_WEIGHTS = {
    EventTier.vct_international: 1.0,
    EventTier.vct_challengers: 0.6,
    EventTier.game_changers: 0.5,
    EventTier.tier3: 0.3,
}

SHORT_HALF_LIFE = 35.0   # ~5 weeks — recent form
LONG_HALF_LIFE = 139.0   # ~20 weeks — baseline


@dataclass
class TeamStatHistory:
    """Aggregated historical stats for a team, ready for time-decay."""
    dates: list[date]
    ratings: list[float]
    adrs: list[float]
    kast_pcts: list[float]
    fk_fd_diffs: list[float]
    map_wins: list[bool]       # per map result
    match_wins: list[bool]     # per match


async def _get_team_stat_history(
    session: AsyncSession,
    team_id: int,
    before_date: date,
    map_id: int | None = None,
    max_matches: int = 100,
) -> TeamStatHistory:
    """Query historical player stats for a team, optionally filtered to a specific map."""
    # Get recent matches for this team
    match_q = (
        select(Match)
        .where(
            and_(
                Match.match_date < before_date,
                (Match.team_a_id == team_id) | (Match.team_b_id == team_id),
            )
        )
        .order_by(Match.match_date.desc())
        .limit(max_matches)
    )
    matches_result = await session.execute(match_q)
    matches = matches_result.scalars().all()

    history = TeamStatHistory(
        dates=[], ratings=[], adrs=[], kast_pcts=[], fk_fd_diffs=[],
        map_wins=[], match_wins=[],
    )

    for match in matches:
        match_date = match.match_date.date() if hasattr(match.match_date, 'date') else match.match_date

        # Match-level win
        is_match_win = match.winner_id == team_id
        history.match_wins.append(is_match_win)

        # Get map results for this match
        mr_q = select(MapResult).where(MapResult.match_id == match.match_id)
        if map_id is not None:
            mr_q = mr_q.where(MapResult.map_id == map_id)

        map_results = (await session.execute(mr_q)).scalars().all()

        for mr in map_results:
            # Get player stats for this team on this map
            ps_q = select(PlayerMapStats).where(
                and_(
                    PlayerMapStats.map_result_id == mr.map_result_id,
                    PlayerMapStats.team_id == team_id,
                )
            )
            player_stats = (await session.execute(ps_q)).scalars().all()

            if not player_stats:
                continue

            # Aggregate team averages
            ratings = [float(ps.rating) for ps in player_stats if ps.rating is not None]
            adrs = [float(ps.adr) for ps in player_stats if ps.adr is not None]
            kasts = [float(ps.kast_pct) for ps in player_stats if ps.kast_pct is not None]
            fk_fds = [
                (ps.first_kills or 0) - (ps.first_deaths or 0)
                for ps in player_stats
            ]

            if ratings:
                history.dates.append(match_date)
                history.ratings.append(sum(ratings) / len(ratings))
                history.adrs.append(sum(adrs) / len(adrs) if adrs else 0.0)
                history.kast_pcts.append(sum(kasts) / len(kasts) if kasts else 0.0)
                history.fk_fd_diffs.append(sum(fk_fds) / len(fk_fds))
                history.map_wins.append(mr.winner_id == team_id)

    return history


async def _get_h2h_record(
    session: AsyncSession,
    team_a_id: int,
    team_b_id: int,
    before_date: date,
    map_id: int | None = None,
) -> tuple[list[date], list[bool]]:
    """Get head-to-head win record for team_a vs team_b."""
    match_q = (
        select(Match)
        .where(
            and_(
                Match.match_date < before_date,
                (
                    (Match.team_a_id == team_a_id) & (Match.team_b_id == team_b_id)
                ) | (
                    (Match.team_a_id == team_b_id) & (Match.team_b_id == team_a_id)
                ),
            )
        )
        .order_by(Match.match_date.desc())
        .limit(20)
    )
    matches = (await session.execute(match_q)).scalars().all()

    dates: list[date] = []
    wins: list[bool] = []

    for match in matches:
        match_date = match.match_date.date() if hasattr(match.match_date, 'date') else match.match_date

        if map_id is not None:
            mr_q = select(MapResult).where(
                and_(MapResult.match_id == match.match_id, MapResult.map_id == map_id)
            )
            map_results = (await session.execute(mr_q)).scalars().all()
            for mr in map_results:
                dates.append(match_date)
                wins.append(mr.winner_id == team_a_id)
        else:
            dates.append(match_date)
            wins.append(match.winner_id == team_a_id)

    return dates, wins


async def _get_event_tier_weight(session: AsyncSession, event_id: int | None) -> float:
    """Get the tier weight for a match's event."""
    if event_id is None:
        return TIER_WEIGHTS[EventTier.tier3]

    event = (await session.execute(select(Event).where(Event.event_id == event_id))).scalar_one_or_none()
    if event is None:
        return TIER_WEIGHTS[EventTier.tier3]

    return TIER_WEIGHTS.get(event.tier, 0.3)


async def _get_map_pick_info(
    session: AsyncSession,
    match_id: int,
    map_id: int,
    team_a_id: int,
    team_b_id: int,
) -> str:
    """Determine who picked the map: 'team_a', 'team_b', or 'decider'."""
    veto_q = select(MapVeto).where(
        and_(
            MapVeto.match_id == match_id,
            MapVeto.map_id == map_id,
            MapVeto.action == VetoAction.pick,
        )
    )
    veto = (await session.execute(veto_q)).scalar_one_or_none()

    if veto is None:
        return "decider"
    if veto.team_id == team_a_id:
        return "team_a"
    if veto.team_id == team_b_id:
        return "team_b"
    return "decider"


async def compute_feature_vector(
    session: AsyncSession,
    match: Match,
    map_result: MapResult,
) -> dict[str, float | str]:
    """Compute the full feature vector for a single map prediction.

    Returns a dict of feature_name → value.
    """
    ref_date = match.match_date.date() if hasattr(match.match_date, 'date') else match.match_date
    map_id = map_result.map_id
    team_a_id = match.team_a_id
    team_b_id = match.team_b_id

    # Fetch histories
    hist_a = await _get_team_stat_history(session, team_a_id, ref_date)
    hist_b = await _get_team_stat_history(session, team_b_id, ref_date)
    hist_a_map = await _get_team_stat_history(session, team_a_id, ref_date, map_id=map_id)
    hist_b_map = await _get_team_stat_history(session, team_b_id, ref_date, map_id=map_id)

    # Head-to-head
    h2h_dates, h2h_wins = await _get_h2h_record(session, team_a_id, team_b_id, ref_date)
    h2h_map_dates, h2h_map_wins = await _get_h2h_record(
        session, team_a_id, team_b_id, ref_date, map_id=map_id
    )

    # Event tier
    event_weight = await _get_event_tier_weight(session, match.event_id)

    # Map pick info
    map_pick = await _get_map_pick_info(session, match.match_id, map_id, team_a_id, team_b_id)

    # Get map name and team regions
    map_obj = (await session.execute(select(Map).where(Map.map_id == map_id))).scalar_one_or_none()
    team_a_obj = (await session.execute(select(Team).where(Team.team_id == team_a_id))).scalar_one_or_none()
    team_b_obj = (await session.execute(select(Team).where(Team.team_id == team_b_id))).scalar_one_or_none()

    features: dict[str, float | str] = {}

    # ── Time-decayed performance (short + long half-life) ──
    for prefix, hist in [("a", hist_a), ("b", hist_b)]:
        for hl_name, hl in [("short", SHORT_HALF_LIFE), ("long", LONG_HALF_LIFE)]:
            features[f"{prefix}_rating_{hl_name}"] = compute_time_decayed_stat(
                hist.dates, hist.ratings, ref_date, hl
            )
            features[f"{prefix}_adr_{hl_name}"] = compute_time_decayed_stat(
                hist.dates, hist.adrs, ref_date, hl
            )
            features[f"{prefix}_kast_{hl_name}"] = compute_time_decayed_stat(
                hist.dates, hist.kast_pcts, ref_date, hl
            )
            features[f"{prefix}_fkfd_{hl_name}"] = compute_time_decayed_stat(
                hist.dates, hist.fk_fd_diffs, ref_date, hl
            )

    # ── Map-specific win rates ──
    for prefix, hist_map in [("a", hist_a_map), ("b", hist_b_map)]:
        features[f"{prefix}_map_wr"] = compute_time_decayed_winrate(
            hist_map.dates, hist_map.map_wins, ref_date, SHORT_HALF_LIFE
        )

    # ── Head-to-head ──
    features["h2h_wr"] = compute_time_decayed_winrate(
        h2h_dates, h2h_wins, ref_date, SHORT_HALF_LIFE
    )
    features["h2h_map_wr"] = compute_time_decayed_winrate(
        h2h_map_dates, h2h_map_wins, ref_date, SHORT_HALF_LIFE
    )
    features["h2h_count"] = float(len(h2h_dates))

    # ── Form / momentum ──
    features["a_form_trend"] = compute_form_trend(
        hist_a.dates, hist_a.ratings, ref_date, window=10
    )
    features["b_form_trend"] = compute_form_trend(
        hist_b.dates, hist_b.ratings, ref_date, window=10
    )

    # Win streaks
    for prefix, hist in [("a", hist_a), ("b", hist_b)]:
        streak = 0
        for w in hist.match_wins:
            if w:
                streak += 1
            else:
                break
        features[f"{prefix}_win_streak"] = float(streak)

    # ── Context ──
    features["event_tier_weight"] = event_weight
    features["map_pick"] = map_pick  # categorical
    features["map_name"] = map_obj.name if map_obj else "Unknown"  # categorical
    features["a_region"] = team_a_obj.region or "Unknown"  # categorical
    features["b_region"] = team_b_obj.region or "Unknown"  # categorical

    return features
