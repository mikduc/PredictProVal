"""Show live scraping progress."""
import asyncio
from sqlalchemy import text
from predictproval.db.session import engine


async def main():
    async with engine.connect() as conn:
        progress = await conn.execute(
            text("SELECT source, last_page, updated_at FROM scrape_progress ORDER BY updated_at DESC")
        )
        rows = progress.fetchall()

        matches = await conn.scalar(text("SELECT COUNT(*) FROM matches"))
        maps = await conn.scalar(text("SELECT COUNT(*) FROM map_results"))
        players = await conn.scalar(text("SELECT COUNT(*) FROM player_map_stats"))
        vectors = await conn.scalar(text("SELECT COUNT(*) FROM match_feature_vectors"))

    print(f"\n{'─'*40}")
    print(f"  matches:         {matches}")
    print(f"  map results:     {maps}")
    print(f"  player stats:    {players}")
    print(f"  feature vectors: {vectors}")
    print(f"{'─'*40}")
    for row in rows:
        print(f"  {row[0]}: page {row[1]}  (last update: {row[2]})")
    print(f"{'─'*40}\n")


asyncio.run(main())
