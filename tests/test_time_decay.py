"""Tests for time-decay feature calculations."""

from datetime import date

import numpy as np
import pytest

from predictproval.features.time_decay import (
    compute_form_trend,
    compute_roster_stability,
    compute_time_decayed_stat,
    compute_time_decayed_winrate,
)


class TestTimeDecayedStat:
    def test_single_match_returns_value(self):
        result = compute_time_decayed_stat(
            match_dates=[date(2026, 5, 1)],
            stat_values=[1.25],
            reference_date=date(2026, 5, 10),
            half_life_days=35.0,
        )
        assert abs(result - 1.25) < 0.01

    def test_empty_input_returns_zero(self):
        result = compute_time_decayed_stat([], [], date(2026, 5, 10))
        assert result == 0.0

    def test_recent_match_weighted_more(self):
        # Recent match has higher rating, should pull average up
        result = compute_time_decayed_stat(
            match_dates=[date(2026, 1, 1), date(2026, 5, 1)],
            stat_values=[0.80, 1.50],
            reference_date=date(2026, 5, 10),
            half_life_days=35.0,
        )
        # Should be much closer to 1.50 (recent) than 0.80 (old)
        assert result > 1.30

    def test_equal_dates_gives_average(self):
        result = compute_time_decayed_stat(
            match_dates=[date(2026, 5, 1), date(2026, 5, 1)],
            stat_values=[1.0, 2.0],
            reference_date=date(2026, 5, 10),
        )
        assert abs(result - 1.5) < 0.01

    def test_half_life_behavior(self):
        """A match exactly one half-life ago should have half the weight."""
        ref = date(2026, 5, 10)
        # Match today vs match 35 days ago (one half-life)
        recent_only = compute_time_decayed_stat(
            [ref], [2.0], ref, half_life_days=35.0
        )
        both = compute_time_decayed_stat(
            [ref, date(2026, 4, 5)], [2.0, 0.0], ref, half_life_days=35.0
        )
        # With both: weighted = (1.0*2.0 + 0.5*0.0) / (1.0 + 0.5) = 1.333
        assert abs(both - 1.333) < 0.05

    def test_future_dates_filtered(self):
        result = compute_time_decayed_stat(
            match_dates=[date(2026, 6, 1)],  # future
            stat_values=[1.0],
            reference_date=date(2026, 5, 10),
        )
        assert result == 0.0


class TestTimeDecayedWinrate:
    def test_all_wins_gives_one(self):
        result = compute_time_decayed_winrate(
            match_dates=[date(2026, 5, 1), date(2026, 5, 5)],
            outcomes=[True, True],
            reference_date=date(2026, 5, 10),
        )
        assert abs(result - 1.0) < 0.01

    def test_all_losses_gives_zero(self):
        result = compute_time_decayed_winrate(
            match_dates=[date(2026, 5, 1), date(2026, 5, 5)],
            outcomes=[False, False],
            reference_date=date(2026, 5, 10),
        )
        assert abs(result - 0.0) < 0.01

    def test_no_data_gives_half(self):
        result = compute_time_decayed_winrate([], [], date(2026, 5, 10))
        assert result == 0.5


class TestFormTrend:
    def test_improving_trend_positive(self):
        slope = compute_form_trend(
            match_dates=[date(2026, 4, 1), date(2026, 4, 10), date(2026, 4, 20), date(2026, 5, 1)],
            stat_values=[0.80, 0.90, 1.00, 1.10],
            reference_date=date(2026, 5, 10),
        )
        assert slope > 0

    def test_declining_trend_negative(self):
        slope = compute_form_trend(
            match_dates=[date(2026, 4, 1), date(2026, 4, 10), date(2026, 4, 20), date(2026, 5, 1)],
            stat_values=[1.10, 1.00, 0.90, 0.80],
            reference_date=date(2026, 5, 10),
        )
        assert slope < 0

    def test_insufficient_data_returns_zero(self):
        assert compute_form_trend([date(2026, 5, 1)], [1.0], date(2026, 5, 10)) == 0.0
        assert compute_form_trend([], [], date(2026, 5, 10)) == 0.0


class TestRosterStability:
    def test_no_changes_stable(self):
        days, count = compute_roster_stability([], date(2026, 5, 10))
        assert days == 365
        assert count == 0

    def test_recent_change(self):
        days, count = compute_roster_stability(
            [date(2026, 5, 1)],
            date(2026, 5, 10),
        )
        assert days == 9
        assert count >= 1
