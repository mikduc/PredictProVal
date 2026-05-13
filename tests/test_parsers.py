"""Tests for VLR.gg HTML parsers."""

import pytest

from predictproval.scraper.parsers import (
    _extract_map_name,
    _extract_vlr_id,
    _safe_float,
    _safe_int,
)


class TestSafeInt:
    def test_valid(self):
        assert _safe_int("42") == 42

    def test_whitespace(self):
        assert _safe_int("  42  ") == 42

    def test_comma(self):
        assert _safe_int("1,234") == 1234

    def test_none(self):
        assert _safe_int(None) is None

    def test_invalid(self):
        assert _safe_int("abc") is None


class TestSafeFloat:
    def test_valid(self):
        assert _safe_float("1.25") == 1.25

    def test_percentage(self):
        assert _safe_float("72%") == 72.0

    def test_none(self):
        assert _safe_float(None) is None


class TestExtractVlrId:
    def test_match_url(self):
        assert _extract_vlr_id("/674838/sentinels-vs-evil-geniuses") == 674838

    def test_team_url(self):
        assert _extract_vlr_id("/team/2/sentinels") == 2

    def test_invalid_url(self):
        with pytest.raises(ValueError):
            _extract_vlr_id("/no-numbers-here")


class TestExtractMapName:
    def test_pearl(self):
        assert _extract_map_name("EG pick Pearl") == "Pearl"

    def test_split(self):
        assert _extract_map_name("SEN pick Split") == "Split"

    def test_fracture_remains(self):
        assert _extract_map_name("Fracture remains") == "Fracture"

    def test_no_map(self):
        assert _extract_map_name("no map here") is None

    def test_case_insensitive(self):
        assert _extract_map_name("pick BIND for") == "Bind"
