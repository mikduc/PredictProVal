"""End-to-end demo: query the database and show the full pipeline results."""
import asyncio
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from sqlalchemy import select, func, text
from predictproval.db.session import get_session
from predictproval.db.models import (
    Match, MapResult, PlayerMapStats, Team, Player,
    Map, Event, MatchFeatureVector, Agent, MapVeto,
)

console = Console()

async def demo():
    async with get_session() as session:
        # ── 1. Database Overview ─────────────────────────────────────────
        counts = {}
        for label, model in [
            ("Teams", Team), ("Players", Player), ("Matches", Match),
            ("Map Results", MapResult), ("Player Stats", PlayerMapStats),
            ("Feature Vectors", MatchFeatureVector), ("Events", Event),
            ("Agents (seeded)", Agent), ("Maps (seeded)", Map),
            ("Map Vetoes", MapVeto),
        ]:
            result = await session.execute(select(func.count()).select_from(model))
            counts[label] = result.scalar()

        t = Table(title="📊 PredictProVal Database Overview", show_lines=True)
        t.add_column("Table", style="cyan", width=20)
        t.add_column("Records", style="green", justify="right")
        for k, v in counts.items():
            t.add_row(k, str(v))
        console.print(t)
        console.print()

        # ── 2. Top Matches ───────────────────────────────────────────────
        q = (
            select(Match, Team)
            .join(Team, Team.team_id == Match.team_a_id)
            .order_by(Match.match_date.desc())
            .limit(10)
        )
        matches = (await session.execute(q)).all()

        t2 = Table(title="🏆 Latest 10 Matches (scraped from VLR.gg)")
        t2.add_column("VLR ID", style="cyan")
        t2.add_column("Team A", style="green")
        t2.add_column("Score", style="yellow", justify="center")
        t2.add_column("Team B", style="red")
        t2.add_column("Date", style="dim")

        for match, team_a in matches:
            team_b_r = await session.execute(
                select(Team).where(Team.team_id == match.team_b_id)
            )
            team_b = team_b_r.scalar_one()
            winner_marker = ""
            if match.winner_id == match.team_a_id:
                winner_marker = " ✓"
            elif match.winner_id == match.team_b_id:
                winner_marker = "✓ "
            date_str = str(match.match_date)[:10] if match.match_date else "N/A"
            t2.add_row(
                str(match.vlr_match_id),
                team_a.name + (" ✓" if match.winner_id == match.team_a_id else ""),
                f"{match.score_a} - {match.score_b}",
                ("✓ " if match.winner_id == match.team_b_id else "") + team_b.name,
                date_str,
            )
        console.print(t2)
        console.print()

        # ── 3. Top Players by Rating ────────────────────────────────────
        top_q = (
            select(
                Player.ign,
                Team.name.label("team"),
                func.avg(PlayerMapStats.rating).label("avg_rating"),
                func.avg(PlayerMapStats.acs).label("avg_acs"),
                func.avg(PlayerMapStats.adr).label("avg_adr"),
                func.count().label("maps_played"),
            )
            .join(Player, Player.player_id == PlayerMapStats.player_id)
            .join(Team, Team.team_id == PlayerMapStats.team_id)
            .group_by(Player.ign, Team.name)
            .having(func.count() >= 3)
            .order_by(func.avg(PlayerMapStats.rating).desc())
            .limit(15)
        )
        top_players = (await session.execute(top_q)).all()

        t3 = Table(title="⭐ Top 15 Players by Avg Rating (min 3 maps)")
        t3.add_column("Player", style="cyan")
        t3.add_column("Team", style="green")
        t3.add_column("Avg Rating", style="yellow", justify="right")
        t3.add_column("Avg ACS", justify="right")
        t3.add_column("Avg ADR", justify="right")
        t3.add_column("Maps", justify="right", style="dim")

        for row in top_players:
            t3.add_row(
                row.ign, row.team,
                f"{row.avg_rating:.2f}",
                f"{row.avg_acs:.0f}",
                f"{row.avg_adr:.0f}",
                str(row.maps_played),
            )
        console.print(t3)
        console.print()

        # ── 4. Feature Vector Sample ────────────────────────────────────
        fv_q = (
            select(MatchFeatureVector, Match)
            .join(Match, Match.match_id == MatchFeatureVector.match_id)
            .join(MapResult, MapResult.map_result_id == MatchFeatureVector.map_result_id)
            .order_by(Match.match_date.desc())
            .limit(1)
        )
        fv_row = (await session.execute(fv_q)).first()
        if fv_row:
            fv, match = fv_row
            team_a_r = await session.execute(select(Team).where(Team.team_id == match.team_a_id))
            team_b_r = await session.execute(select(Team).where(Team.team_id == match.team_b_id))
            ta = team_a_r.scalar_one()
            tb = team_b_r.scalar_one()

            console.print(Panel(
                f"[cyan]Match:[/cyan] {ta.name} vs {tb.name} | "
                f"[cyan]Map:[/cyan] {fv.features.get('map_name', 'N/A')} | "
                f"[cyan]Label:[/cyan] {'Team A won' if fv.label else 'Team B won'}",
                title="🔬 Sample Feature Vector",
            ))

            t4 = Table(show_header=True, header_style="bold magenta")
            t4.add_column("Feature", style="cyan", width=22)
            t4.add_column("Value", style="green", justify="right")
            for key, val in sorted(fv.features.items()):
                if isinstance(val, float):
                    t4.add_row(key, f"{val:.4f}")
                else:
                    t4.add_row(key, str(val))
            console.print(t4)

        console.print()
        console.print("[bold green]✅ End-to-end pipeline complete![/bold green]")
        console.print("[dim]Scraped → Parsed → Persisted → Features Computed → Ready for ML[/dim]")


if __name__ == "__main__":
    asyncio.run(demo())
