"""Feature computation pipeline — batch compute and store feature vectors."""

from __future__ import annotations

import logging
from datetime import date

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from predictproval.db.models import MapResult, Match, MatchFeatureVector
from predictproval.db.session import get_session
from predictproval.features.compute import compute_feature_vector

logger = logging.getLogger(__name__)


async def compute_all_features(
    start_date: date | None = None,
    end_date: date | None = None,
) -> int:
    """Compute feature vectors for all map results in a date range.

    Skips matches that already have computed vectors.

    Returns:
        Number of feature vectors computed.
    """
    count = 0

    async with get_session() as session:
        # Get matches in range
        q = select(Match).order_by(Match.match_date)
        if start_date:
            q = q.where(Match.match_date >= start_date)
        if end_date:
            q = q.where(Match.match_date <= end_date)

        matches = (await session.execute(q)).scalars().all()
        logger.info("Computing features for %d matches", len(matches))

        for match in matches:
            # Get map results
            mr_q = select(MapResult).where(MapResult.match_id == match.match_id)
            map_results = (await session.execute(mr_q)).scalars().all()

            for mr in map_results:
                # Skip if already computed
                existing = await session.execute(
                    select(MatchFeatureVector).where(
                        and_(
                            MatchFeatureVector.match_id == match.match_id,
                            MatchFeatureVector.map_result_id == mr.map_result_id,
                        )
                    )
                )
                if existing.scalar_one_or_none():
                    continue

                try:
                    features = await compute_feature_vector(session, match, mr)

                    # Label: did team_a win this map?
                    label = mr.winner_id == match.team_a_id

                    session.add(
                        MatchFeatureVector(
                            match_id=match.match_id,
                            map_result_id=mr.map_result_id,
                            features=features,
                            label=label,
                        )
                    )
                    count += 1

                    if count % 100 == 0:
                        logger.info("Computed %d feature vectors so far", count)

                except Exception:
                    logger.exception(
                        "Failed to compute features for match %d, map %d",
                        match.match_id,
                        mr.map_result_id,
                    )

    logger.info("Total feature vectors computed: %d", count)
    return count
