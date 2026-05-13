"""Seed reference data (agents, maps) and helpers."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from predictproval.db.models import Agent, AgentRole, Map

# Current Valorant agents as of 2026
AGENTS: list[tuple[str, AgentRole]] = [
    ("Brimstone", AgentRole.controller),
    ("Viper", AgentRole.controller),
    ("Omen", AgentRole.controller),
    ("Astra", AgentRole.controller),
    ("Harbor", AgentRole.controller),
    ("Clove", AgentRole.controller),
    ("Jett", AgentRole.duelist),
    ("Phoenix", AgentRole.duelist),
    ("Raze", AgentRole.duelist),
    ("Reyna", AgentRole.duelist),
    ("Yoru", AgentRole.duelist),
    ("Neon", AgentRole.duelist),
    ("Iso", AgentRole.duelist),
    ("Waylay", AgentRole.duelist),
    ("Sova", AgentRole.initiator),
    ("Breach", AgentRole.initiator),
    ("Skye", AgentRole.initiator),
    ("KAY/O", AgentRole.initiator),
    ("Fade", AgentRole.initiator),
    ("Gekko", AgentRole.initiator),
    ("Tejo", AgentRole.initiator),
    ("Cypher", AgentRole.sentinel),
    ("Killjoy", AgentRole.sentinel),
    ("Sage", AgentRole.sentinel),
    ("Chamber", AgentRole.sentinel),
    ("Deadlock", AgentRole.sentinel),
    ("Vyse", AgentRole.sentinel),
    ("Veto", AgentRole.sentinel),
]

MAPS: list[tuple[str, bool]] = [
    ("Bind", True),
    ("Haven", True),
    ("Split", True),
    ("Ascent", False),
    ("Icebox", False),
    ("Breeze", False),
    ("Fracture", True),
    ("Pearl", True),
    ("Lotus", True),
    ("Sunset", True),
    ("Abyss", True),
]


async def seed_reference_data(session: AsyncSession) -> None:
    """Insert agents and maps if they don't already exist."""
    # Seed agents
    existing = (await session.execute(select(Agent.name))).scalars().all()
    existing_set = set(existing)
    for name, role in AGENTS:
        if name not in existing_set:
            session.add(Agent(name=name, role=role))

    # Seed maps
    existing_maps = (await session.execute(select(Map.name))).scalars().all()
    existing_map_set = set(existing_maps)
    for name, is_active in MAPS:
        if name not in existing_map_set:
            session.add(Map(name=name, is_active=is_active))

    await session.flush()
