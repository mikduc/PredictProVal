"""CLI entry point for PredictProVal."""

from __future__ import annotations

import asyncio
import logging
import sys

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

console = Console()


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, console=console)],
    )


@click.group()
@click.option("--log-level", default="INFO", help="Logging level")
def main(log_level: str) -> None:
    """PredictProVal — Valorant Pre-Match Prediction System."""
    _setup_logging(log_level)


# ── Database commands ──────────────────────────────────────────────────────────


@main.group()
def db() -> None:
    """Database management commands."""


@db.command()
def init() -> None:
    """Create all tables and seed reference data."""
    from predictproval.db.models import Base
    from predictproval.db.seed import seed_reference_data
    from predictproval.db.session import engine, get_session

    async def _init() -> None:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with get_session() as session:
            await seed_reference_data(session)
        console.print("[green]Database initialized and seeded.[/green]")

    asyncio.run(_init())


@db.command()
def drop() -> None:
    """Drop all tables (destructive!)."""
    if not click.confirm("This will DROP ALL TABLES. Continue?"):
        return

    from predictproval.db.models import Base
    from predictproval.db.session import engine

    async def _drop() -> None:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        console.print("[red]All tables dropped.[/red]")

    asyncio.run(_drop())


# ── Scraper commands ───────────────────────────────────────────────────────────


@main.group()
def scrape() -> None:
    """Web scraping commands."""


@scrape.command()
@click.option("--max-pages", default=None, type=int, help="Max result pages to scrape")
def vlr(max_pages: int | None) -> None:
    """Scrape VLR.gg match data."""
    from predictproval.scraper.pipeline import run_vlr_pipeline

    async def _run() -> None:
        stats = await run_vlr_pipeline(max_pages=max_pages)

        table = Table(title="VLR Scraping Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        for key, val in stats.items():
            table.add_row(key, str(val))
        console.print(table)

    asyncio.run(_run())


@scrape.command()
def full() -> None:
    """Run the full scraping pipeline (VLR + Liquipedia)."""
    from predictproval.scraper.pipeline import run_full_pipeline

    async def _run() -> None:
        stats = await run_full_pipeline()
        console.print(stats)

    asyncio.run(_run())


# ── Feature commands ───────────────────────────────────────────────────────────


@main.group()
def features() -> None:
    """Feature engineering commands."""


@features.command()
@click.option("--start-date", default=None, help="Start date (YYYY-MM-DD)")
@click.option("--end-date", default=None, help="End date (YYYY-MM-DD)")
def compute(start_date: str | None, end_date: str | None) -> None:
    """Compute feature vectors for all matches in date range."""
    from datetime import date, datetime

    from predictproval.features.pipeline import compute_all_features

    sd = datetime.strptime(start_date, "%Y-%m-%d").date() if start_date else None
    ed = datetime.strptime(end_date, "%Y-%m-%d").date() if end_date else None

    async def _run() -> None:
        count = await compute_all_features(start_date=sd, end_date=ed)
        console.print(f"[green]Computed features for {count} map results.[/green]")

    asyncio.run(_run())


if __name__ == "__main__":
    main()
