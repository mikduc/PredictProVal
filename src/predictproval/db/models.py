"""SQLAlchemy ORM models for PredictProVal."""

from __future__ import annotations

import enum
from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


# ── Enums ──────────────────────────────────────────────────────────────────────


class AgentRole(str, enum.Enum):
    duelist = "duelist"
    initiator = "initiator"
    controller = "controller"
    sentinel = "sentinel"


class EventTier(str, enum.Enum):
    vct_international = "vct_international"
    vct_challengers = "vct_challengers"
    game_changers = "game_changers"
    tier3 = "tier3"


class PlayerRole(str, enum.Enum):
    duelist = "duelist"
    initiator = "initiator"
    controller = "controller"
    sentinel = "sentinel"
    igl = "igl"
    flex = "flex"


class VetoAction(str, enum.Enum):
    pick = "pick"
    ban = "ban"
    remaining = "remaining"


# ── Dimension Tables ───────────────────────────────────────────────────────────


class Team(Base):
    __tablename__ = "teams"

    team_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    vlr_id: Mapped[int] = mapped_column(Integer, unique=True, nullable=False)
    liquipedia_slug: Mapped[str | None] = mapped_column(String(255))
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    region: Mapped[str | None] = mapped_column(String(50))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    roster_periods: Mapped[list[RosterPeriod]] = relationship(back_populates="team")


class Player(Base):
    __tablename__ = "players"

    player_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    vlr_id: Mapped[int] = mapped_column(Integer, unique=True, nullable=False)
    ign: Mapped[str] = mapped_column(String(100), nullable=False)
    real_name: Mapped[str | None] = mapped_column(String(255))
    country: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    roster_periods: Mapped[list[RosterPeriod]] = relationship(back_populates="player")


class Agent(Base):
    __tablename__ = "agents"

    agent_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    role: Mapped[AgentRole] = mapped_column(Enum(AgentRole), nullable=False)


class Map(Base):
    __tablename__ = "maps"

    map_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    added_patch: Mapped[str | None] = mapped_column(String(20))
    removed_patch: Mapped[str | None] = mapped_column(String(20))


class Event(Base):
    __tablename__ = "events"

    event_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    vlr_event_id: Mapped[int] = mapped_column(Integer, unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(500), nullable=False)
    tier: Mapped[EventTier] = mapped_column(Enum(EventTier), nullable=False)
    region: Mapped[str | None] = mapped_column(String(50))
    start_date: Mapped[date | None] = mapped_column(Date)
    end_date: Mapped[date | None] = mapped_column(Date)


class Patch(Base):
    __tablename__ = "patches"

    patch_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version: Mapped[str] = mapped_column(String(20), unique=True, nullable=False)
    release_date: Mapped[date] = mapped_column(Date, nullable=False)
    major_changes: Mapped[list[str] | None] = mapped_column(ARRAY(Text))


# ── Roster Tracking (Roster Swap Problem) ─────────────────────────────────────


class RosterPeriod(Base):
    __tablename__ = "roster_periods"

    roster_period_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.team_id"), nullable=False)
    player_id: Mapped[int] = mapped_column(ForeignKey("players.player_id"), nullable=False)
    role: Mapped[PlayerRole | None] = mapped_column(Enum(PlayerRole))
    joined_date: Mapped[date] = mapped_column(Date, nullable=False)
    left_date: Mapped[date | None] = mapped_column(Date)
    source: Mapped[str | None] = mapped_column(String(50))

    team: Mapped[Team] = relationship(back_populates="roster_periods")
    player: Mapped[Player] = relationship(back_populates="roster_periods")

    __table_args__ = (
        Index("ix_roster_team_dates", "team_id", "joined_date", "left_date"),
    )


# ── Match Fact Tables ──────────────────────────────────────────────────────────


class Match(Base):
    __tablename__ = "matches"

    match_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    vlr_match_id: Mapped[int] = mapped_column(Integer, unique=True, nullable=False)
    event_id: Mapped[int | None] = mapped_column(ForeignKey("events.event_id"))
    team_a_id: Mapped[int] = mapped_column(ForeignKey("teams.team_id"), nullable=False)
    team_b_id: Mapped[int] = mapped_column(ForeignKey("teams.team_id"), nullable=False)
    best_of: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    score_a: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    score_b: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    winner_id: Mapped[int | None] = mapped_column(ForeignKey("teams.team_id"))
    match_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    patch_id: Mapped[int | None] = mapped_column(ForeignKey("patches.patch_id"))
    scraped_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    event: Mapped[Event | None] = relationship()
    team_a: Mapped[Team] = relationship(foreign_keys=[team_a_id])
    team_b: Mapped[Team] = relationship(foreign_keys=[team_b_id])
    winner: Mapped[Team | None] = relationship(foreign_keys=[winner_id])
    map_results: Mapped[list[MapResult]] = relationship(back_populates="match")
    vetoes: Mapped[list[MapVeto]] = relationship(back_populates="match")

    __table_args__ = (
        Index("ix_match_date_team_a", "match_date", "team_a_id"),
        Index("ix_match_date_team_b", "match_date", "team_b_id"),
    )


class MapResult(Base):
    __tablename__ = "map_results"

    map_result_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.match_id"), nullable=False)
    map_id: Mapped[int] = mapped_column(ForeignKey("maps.map_id"), nullable=False)
    map_number: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    pick_team_id: Mapped[int | None] = mapped_column(ForeignKey("teams.team_id"))

    team_a_rounds_atk: Mapped[int] = mapped_column(SmallInteger, default=0)
    team_a_rounds_def: Mapped[int] = mapped_column(SmallInteger, default=0)
    team_a_rounds_ot: Mapped[int] = mapped_column(SmallInteger, default=0)
    team_b_rounds_atk: Mapped[int] = mapped_column(SmallInteger, default=0)
    team_b_rounds_def: Mapped[int] = mapped_column(SmallInteger, default=0)
    team_b_rounds_ot: Mapped[int] = mapped_column(SmallInteger, default=0)

    team_a_score: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    team_b_score: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    winner_id: Mapped[int | None] = mapped_column(ForeignKey("teams.team_id"))

    match: Mapped[Match] = relationship(back_populates="map_results")
    map: Mapped[Map] = relationship()
    player_stats: Mapped[list[PlayerMapStats]] = relationship(back_populates="map_result")

    __table_args__ = (
        Index("ix_map_result_match_map", "match_id", "map_id"),
    )


class PlayerMapStats(Base):
    __tablename__ = "player_map_stats"

    stat_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    map_result_id: Mapped[int] = mapped_column(
        ForeignKey("map_results.map_result_id"), nullable=False
    )
    player_id: Mapped[int] = mapped_column(ForeignKey("players.player_id"), nullable=False)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.team_id"), nullable=False)
    agent_id: Mapped[int] = mapped_column(ForeignKey("agents.agent_id"), nullable=False)

    rating: Mapped[float | None] = mapped_column(Numeric(4, 2))
    acs: Mapped[int | None] = mapped_column(SmallInteger)
    adr: Mapped[float | None] = mapped_column(Numeric(5, 1))
    kills: Mapped[int | None] = mapped_column(SmallInteger)
    deaths: Mapped[int | None] = mapped_column(SmallInteger)
    assists: Mapped[int | None] = mapped_column(SmallInteger)
    kast_pct: Mapped[float | None] = mapped_column(Numeric(5, 2))
    first_kills: Mapped[int | None] = mapped_column(SmallInteger)
    first_deaths: Mapped[int | None] = mapped_column(SmallInteger)
    hs_pct: Mapped[float | None] = mapped_column(Numeric(5, 2))
    clutch_wins: Mapped[int | None] = mapped_column(SmallInteger)
    clutch_attempts: Mapped[int | None] = mapped_column(SmallInteger)

    map_result: Mapped[MapResult] = relationship(back_populates="player_stats")
    player: Mapped[Player] = relationship()
    team: Mapped[Team] = relationship()
    agent: Mapped[Agent] = relationship()

    __table_args__ = (
        Index("ix_player_stats_player", "player_id", "map_result_id"),
    )


class MapVeto(Base):
    __tablename__ = "map_vetoes"

    veto_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.match_id"), nullable=False)
    veto_order: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    team_id: Mapped[int | None] = mapped_column(ForeignKey("teams.team_id"))
    map_id: Mapped[int] = mapped_column(ForeignKey("maps.map_id"), nullable=False)
    action: Mapped[VetoAction] = mapped_column(Enum(VetoAction), nullable=False)

    match: Mapped[Match] = relationship(back_populates="vetoes")
    team: Mapped[Team | None] = relationship()
    map: Mapped[Map] = relationship()


# ── Feature Store ──────────────────────────────────────────────────────────────


class TeamFeatureSnapshot(Base):
    __tablename__ = "team_feature_snapshots"

    snapshot_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    team_id: Mapped[int] = mapped_column(ForeignKey("teams.team_id"), nullable=False)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    map_id: Mapped[int | None] = mapped_column(ForeignKey("maps.map_id"))
    feature_name: Mapped[str] = mapped_column(String(100), nullable=False)
    feature_value: Mapped[float] = mapped_column(Numeric(12, 6), nullable=False)

    __table_args__ = (
        UniqueConstraint("team_id", "as_of_date", "map_id", "feature_name"),
        Index("ix_feature_snap_lookup", "team_id", "as_of_date", "map_id"),
    )


class MatchFeatureVector(Base):
    __tablename__ = "match_feature_vectors"

    vector_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    match_id: Mapped[int] = mapped_column(ForeignKey("matches.match_id"), nullable=False)
    map_result_id: Mapped[int | None] = mapped_column(ForeignKey("map_results.map_result_id"))
    features: Mapped[dict] = mapped_column(JSONB, nullable=False)
    label: Mapped[bool] = mapped_column(Boolean, nullable=False)  # True = team_a won
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# ── Scraper Progress Tracking ─────────────────────────────────────────────────


class ScrapeProgress(Base):
    __tablename__ = "scrape_progress"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(String(50), nullable=False)  # 'vlr_matches', etc.
    last_page: Mapped[int] = mapped_column(Integer, default=0)
    last_vlr_id: Mapped[int | None] = mapped_column(Integer)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        UniqueConstraint("source"),
    )
