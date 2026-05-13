"""Demo: live scrape + parse a single VLR.gg match page."""

import asyncio

from predictproval.scraper.client import ScraperClient, VLR_BASE
from predictproval.scraper.parsers import parse_match_detail


async def main():
    print("=" * 60)
    print("  PredictProVal - Live Scraper Demo")
    print("=" * 60)
    print()
    print("  Fetching: SEN vs EG (EWC 2026 Americas Qualifier)")
    print("  URL: vlr.gg/674838")
    print()

    async with ScraperClient(VLR_BASE) as client:
        html = await client.get("/674838/sentinels-vs-evil-geniuses-esports-world-cup-2026-americas-qualifier-stage-1-ubsf")

    print(f"  HTML fetched: {len(html):,} chars")
    print()

    # Parse it
    detail = parse_match_detail(html, vlr_match_id=674838)

    print(f"  Match: {detail.team_a_name} vs {detail.team_b_name}")
    print(f"  Score: {detail.score_a} - {detail.score_b}")
    print(f"  Best-of: BO{detail.best_of}")
    print(f"  Event: {detail.event_name}")
    print(f"  Date: {detail.match_date}")
    print()

    # Vetoes
    if detail.vetoes:
        print("  Map Vetoes:")
        for v in detail.vetoes:
            team = v.team_name or "---"
            print(f"    {v.order}. {team} {v.action} {v.map_name}")
        print()

    # Maps
    print(f"  Maps played: {len(detail.maps)}")
    for m in detail.maps:
        print(f"    Map {m.map_number}: {m.map_name} ({m.team_a_score}-{m.team_b_score})")
        print(f"      Players with stats: {len(m.player_stats)}")
        if m.player_stats:
            # Show top fragger
            top = max(m.player_stats, key=lambda p: p.rating or 0)
            print(f"      Top rated: {top.player_name} ({top.rating}) on {top.agents}")
    print()
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
