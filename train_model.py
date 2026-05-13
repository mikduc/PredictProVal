"""Train the CatBoost model from stored feature vectors."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import select

from predictproval.db.models import Match, MatchFeatureVector
from predictproval.db.session import get_session
from predictproval.models.catboost_model import (
    evaluate_model,
    prepare_dataframe,
    save_model,
    train_catboost,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


async def load_feature_vectors() -> tuple[list[dict], list[bool], list[str]]:
    """Load all feature vectors + labels + match dates from DB."""
    rows: list[tuple[dict, bool, str]] = []
    async with get_session() as session:
        result = await session.execute(
            select(MatchFeatureVector, Match)
            .join(Match, MatchFeatureVector.match_id == Match.match_id)
            .order_by(Match.match_date)
        )
        for vec, match in result:
            rows.append((vec.features, vec.label, match.match_date.isoformat()))

    features = [r[0] for r in rows]
    labels = [r[1] for r in rows]
    dates = [r[2] for r in rows]
    return features, labels, dates


def split_data(
    df: pd.DataFrame,
    train_end: str = "2025-07-01",
    val_end: str = "2026-01-01",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df["match_date"] = pd.to_datetime(df["match_date"])
    train = df[df["match_date"] < train_end].copy()
    val = df[(df["match_date"] >= train_end) & (df["match_date"] < val_end)].copy()
    test = df[df["match_date"] >= val_end].copy()
    return train, val, test


async def main():
    logger.info("Loading feature vectors from database...")
    features, labels, dates = await load_feature_vectors()
    total = len(features)
    logger.info("Loaded %d feature vectors", total)

    if total == 0:
        logger.error("No feature vectors found. Run: ppv features compute")
        return

    df = prepare_dataframe(features, labels)
    df["match_date"] = dates

    train_df, val_df, test_df = split_data(df)
    logger.info(
        "Split — train: %d  val: %d  test: %d", len(train_df), len(val_df), len(test_df)
    )

    # Fall back: if any split is too small, train on everything with no eval set
    if len(train_df) < 10:
        logger.warning("Too little training data after split — training on full dataset")
        train_df = df.copy()
        val_df = None
        test_df = None
    elif len(val_df) < 5:
        logger.warning("Validation set too small — training without early stopping")
        val_df = None

    logger.info("Training CatBoost...")
    model = train_catboost(
        train_df,
        val_df=val_df if val_df is not None and len(val_df) >= 5 else None,
        iterations=500,
        learning_rate=0.05,
        depth=5,
    )

    if test_df is not None and len(test_df) >= 5:
        logger.info("Evaluating on test set (%d samples)...", len(test_df))
        metrics = evaluate_model(model, test_df)
        logger.info(
            "Test  log_loss=%.4f  brier=%.4f  accuracy=%.4f",
            metrics["log_loss"], metrics["brier_score"], metrics["accuracy"],
        )
    else:
        logger.info("Skipping test evaluation (not enough held-out data)")
        # Evaluate on full training set as sanity check
        metrics = evaluate_model(model, train_df)
        logger.info(
            "Train log_loss=%.4f  brier=%.4f  accuracy=%.4f",
            metrics["log_loss"], metrics["brier_score"], metrics["accuracy"],
        )

    output_path = Path("models/catboost_best.cbm")
    output_path.parent.mkdir(exist_ok=True)
    save_model(model, output_path)
    logger.info("Done. Model saved to %s", output_path)


if __name__ == "__main__":
    asyncio.run(main())
