"""Temporal train/val/test splitting and cross-validation for match data."""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd

logger = logging.getLogger(__name__)


def temporal_split(
    df: pd.DataFrame,
    date_column: str = "match_date",
    train_end: str = "2025-07-01",
    val_end: str = "2026-01-01",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data by date into train / validation / test sets.

    - Train: all matches before train_end
    - Validation: train_end to val_end
    - Test: val_end to present (2026 season)

    No random shuffling — preserves temporal ordering.
    """
    train_cutoff = pd.Timestamp(train_end)
    val_cutoff = pd.Timestamp(val_end)

    df[date_column] = pd.to_datetime(df[date_column])

    train = df[df[date_column] < train_cutoff].copy()
    val = df[(df[date_column] >= train_cutoff) & (df[date_column] < val_cutoff)].copy()
    test = df[df[date_column] >= val_cutoff].copy()

    logger.info(
        "Temporal split: train=%d, val=%d, test=%d",
        len(train), len(val), len(test),
    )

    return train, val, test


def expanding_window_cv(
    df: pd.DataFrame,
    n_folds: int = 5,
    date_column: str = "match_date",
    min_train_months: int = 6,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Generate expanding window cross-validation folds.

    Each fold advances the train/val cutoff, always training on all prior data.
    This prevents data leakage from future matches.

    Returns:
        List of (train_df, val_df) tuples.
    """
    df[date_column] = pd.to_datetime(df[date_column])
    df = df.sort_values(date_column)

    min_date = df[date_column].min()
    max_date = df[date_column].max()

    total_days = (max_date - min_date).days
    min_train_days = min_train_months * 30
    available_days = total_days - min_train_days

    if available_days <= 0:
        logger.warning("Not enough data for %d folds", n_folds)
        return []

    fold_size_days = available_days // (n_folds + 1)
    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []

    for i in range(n_folds):
        train_end = min_date + timedelta(days=min_train_days + fold_size_days * (i + 1))
        val_end = train_end + timedelta(days=fold_size_days)

        train = df[df[date_column] < train_end]
        val = df[(df[date_column] >= train_end) & (df[date_column] < val_end)]

        if len(train) > 0 and len(val) > 0:
            folds.append((train.copy(), val.copy()))
            logger.info(
                "Fold %d: train=%d (→%s), val=%d (→%s)",
                i + 1, len(train), train_end.date(), len(val), val_end.date(),
            )

    return folds
