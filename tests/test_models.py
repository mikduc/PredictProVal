"""Tests for the CatBoost model module."""

import pandas as pd
import pytest

from predictproval.models.catboost_model import ALL_FEATURES, NUMERIC_FEATURES, prepare_dataframe


class TestPrepareDataframe:
    def test_basic_preparation(self):
        vectors = [
            {f: 0.5 for f in NUMERIC_FEATURES}
            | {"map_pick": "team_a", "map_name": "Bind", "a_region": "NA", "b_region": "EMEA"},
            {f: 0.7 for f in NUMERIC_FEATURES}
            | {"map_pick": "team_b", "map_name": "Pearl", "a_region": "APAC", "b_region": "NA"},
        ]
        labels = [True, False]

        df = prepare_dataframe(vectors, labels)

        assert len(df) == 2
        assert set(df.columns) == set(ALL_FEATURES + ["label"])
        assert df["label"].tolist() == [1, 0]

    def test_missing_features_filled(self):
        vectors = [{"a_rating_short": 1.1}]
        labels = [True]

        df = prepare_dataframe(vectors, labels)

        # Should have all features, missing ones filled with defaults
        assert len(df.columns) == len(ALL_FEATURES) + 1
        assert df["a_rating_short"].iloc[0] == 1.1
        assert df["map_name"].iloc[0] == "Unknown"


class TestTemporalValidation:
    def test_temporal_split_no_leakage(self):
        from predictproval.models.validation import temporal_split

        dates = pd.date_range("2024-01-01", "2026-06-01", freq="W")
        df = pd.DataFrame({
            "match_date": dates,
            "value": range(len(dates)),
        })

        train, val, test = temporal_split(df)

        # Train must be before val, val before test
        assert train["match_date"].max() < val["match_date"].min()
        assert val["match_date"].max() < test["match_date"].min()

        # All data accounted for
        assert len(train) + len(val) + len(test) == len(df)
