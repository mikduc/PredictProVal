"""Time-decayed feature calculations for player and team performance."""

from __future__ import annotations

from datetime import date

import numpy as np


def compute_time_decayed_stat(
    match_dates: list[date],
    stat_values: list[float],
    reference_date: date,
    half_life_days: float = 35.0,
) -> float:
    """Compute exponentially time-decayed weighted average of a stat.

    Uses the formula:
        w_i = exp(-λ · Δt_i)
        S_weighted = Σ(w_i · S_i) / Σ(w_i)

    where λ = ln(2) / half_life_days and Δt_i = days since match i.

    Args:
        match_dates: Date of each match (any order).
        stat_values: Stat value per match (e.g., ADR, Rating 2.0).
        reference_date: Date to compute the feature for (typically match day).
        half_life_days: Decay half-life in days. Smaller = more recency bias.

    Returns:
        Weighted average, or 0.0 if no valid data.
    """
    if not match_dates or not stat_values:
        return 0.0

    lambda_ = np.log(2) / half_life_days
    days_ago = np.array(
        [(reference_date - d).days for d in match_dates],
        dtype=np.float64,
    )

    # Filter out future dates (shouldn't happen but guard against data errors)
    valid_mask = days_ago >= 0
    if not valid_mask.any():
        return 0.0

    days_ago = days_ago[valid_mask]
    values = np.array(stat_values, dtype=np.float64)[valid_mask]

    weights = np.exp(-lambda_ * days_ago)
    total_weight = weights.sum()

    if total_weight < 1e-9:
        return 0.0

    return float(np.dot(weights, values) / total_weight)


def compute_time_decayed_winrate(
    match_dates: list[date],
    outcomes: list[bool],
    reference_date: date,
    half_life_days: float = 35.0,
) -> float:
    """Compute time-decayed win rate.

    Args:
        match_dates: Date of each match.
        outcomes: True if won, False if lost.
        reference_date: Reference date for decay calculation.
        half_life_days: Decay half-life.

    Returns:
        Decayed win rate in [0, 1], or 0.5 if no data.
    """
    if not match_dates or not outcomes:
        return 0.5

    return compute_time_decayed_stat(
        match_dates,
        [1.0 if w else 0.0 for w in outcomes],
        reference_date,
        half_life_days,
    )


def compute_form_trend(
    match_dates: list[date],
    stat_values: list[float],
    reference_date: date,
    window: int = 10,
) -> float:
    """Compute linear trend (slope) of a stat over the last N matches.

    Positive slope = improving. Negative = declining.

    Returns:
        Slope coefficient, or 0.0 if insufficient data.
    """
    if len(match_dates) < 2 or len(stat_values) < 2:
        return 0.0

    # Sort by date, take last `window` matches
    paired = sorted(zip(match_dates, stat_values), key=lambda x: x[0])
    paired = paired[-window:]

    if len(paired) < 2:
        return 0.0

    x = np.array([(reference_date - d).days for d, _ in paired], dtype=np.float64)
    y = np.array([v for _, v in paired], dtype=np.float64)

    # Flip x so more recent = higher x value
    x = x.max() - x

    # Simple linear regression slope
    x_mean = x.mean()
    y_mean = y.mean()
    denom = ((x - x_mean) ** 2).sum()

    if abs(denom) < 1e-9:
        return 0.0

    slope = float(((x - x_mean) * (y - y_mean)).sum() / denom)
    return slope


def compute_roster_stability(
    roster_change_dates: list[date],
    reference_date: date,
) -> tuple[int, int]:
    """Compute roster stability metrics.

    Args:
        roster_change_dates: Dates of any roster changes (joins/leaves).
        reference_date: Date to evaluate from.

    Returns:
        (days_since_last_change, num_changes_last_90d)
    """
    if not roster_change_dates:
        return (365, 0)  # Assume stable if no data

    past_changes = [d for d in roster_change_dates if d <= reference_date]
    if not past_changes:
        return (365, 0)

    most_recent = max(past_changes)
    days_since = (reference_date - most_recent).days

    cutoff = date(
        reference_date.year if reference_date.month > 3 else reference_date.year - 1,
        reference_date.month - 3 if reference_date.month > 3 else reference_date.month + 9,
        reference_date.day,
    )
    recent_changes = sum(1 for d in past_changes if d >= cutoff)

    return (days_since, recent_changes)
