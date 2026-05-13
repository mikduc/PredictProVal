"""FastAPI inference API for match predictions."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import select, func as sa_func

from predictproval.db.models import Map, Match, Team
from predictproval.db.session import get_session
from predictproval.models.catboost_model import ALL_FEATURES, load_model

logger = logging.getLogger(__name__)

MODEL_PATH = Path("models/catboost_best.cbm")
STATIC_DIR = Path(__file__).resolve().parent / "static"
_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    if MODEL_PATH.exists():
        _model = load_model(MODEL_PATH)
        logger.info("Loaded CatBoost model from %s", MODEL_PATH)
    else:
        logger.warning("No model found at %s — predictions unavailable", MODEL_PATH)
    yield
    _model = None


app = FastAPI(
    title="PredictProVal",
    description="Valorant Pre-Match Win Probability API",
    version="0.1.0",
    lifespan=lifespan,
)


# ── Request/Response schemas ──────────────────────────────────────────────────


class PredictRequest(BaseModel):
    team_a_id: int
    team_b_id: int
    map_name: str
    event_tier: str = "vct_international"


class PredictResponse(BaseModel):
    team_a_name: str
    team_b_name: str
    map_name: str
    win_prob_a: float
    win_prob_b: float
    confidence: float


class TeamSummary(BaseModel):
    team_id: int
    vlr_id: int
    name: str
    region: str | None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class MapSummary(BaseModel):
    map_id: int
    name: str
    is_active: bool


class MatchSummary(BaseModel):
    match_id: int
    vlr_match_id: int
    team_a_name: str
    team_b_name: str
    score_a: int
    score_b: int
    winner_name: str | None
    best_of: int
    match_date: str
    event_name: str | None


# ── Endpoints ─────────────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="ok", model_loaded=_model is not None)


@app.get("/teams", response_model=list[TeamSummary])
async def list_teams():
    async with get_session() as session:
        result = await session.execute(select(Team).order_by(Team.name).limit(200))
        teams = result.scalars().all()
        return [
            TeamSummary(
                team_id=t.team_id, vlr_id=t.vlr_id, name=t.name, region=t.region
            )
            for t in teams
        ]


@app.get("/maps", response_model=list[MapSummary])
async def list_maps():
    async with get_session() as session:
        result = await session.execute(
            select(Map).where(Map.is_active.is_(True)).order_by(Map.name)
        )
        maps = result.scalars().all()
        return [
            MapSummary(map_id=m.map_id, name=m.name, is_active=m.is_active)
            for m in maps
        ]


@app.get("/matches/recent", response_model=list[MatchSummary])
async def recent_matches(limit: int = 20):
    limit = min(limit, 100)
    async with get_session() as session:
        result = await session.execute(
            select(Match)
            .order_by(Match.match_date.desc())
            .limit(limit)
        )
        matches = result.scalars().all()
        summaries = []
        for m in matches:
            await session.refresh(m, ["team_a", "team_b", "winner", "event"])
            summaries.append(
                MatchSummary(
                    match_id=m.match_id,
                    vlr_match_id=m.vlr_match_id,
                    team_a_name=m.team_a.name,
                    team_b_name=m.team_b.name,
                    score_a=m.score_a,
                    score_b=m.score_b,
                    winner_name=m.winner.name if m.winner else None,
                    best_of=m.best_of,
                    match_date=m.match_date.isoformat(),
                    event_name=m.event.name if m.event else None,
                )
            )
        return summaries


@app.get("/stats")
async def stats():
    async with get_session() as session:
        team_count = (await session.execute(select(sa_func.count(Team.team_id)))).scalar() or 0
        match_count = (await session.execute(select(sa_func.count(Match.match_id)))).scalar() or 0
        return {"teams": team_count, "matches": match_count, "model_loaded": _model is not None}


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    async with get_session() as session:
        team_a = (
            await session.execute(select(Team).where(Team.team_id == req.team_a_id))
        ).scalar_one_or_none()
        team_b = (
            await session.execute(select(Team).where(Team.team_id == req.team_b_id))
        ).scalar_one_or_none()

        if not team_a or not team_b:
            raise HTTPException(status_code=404, detail="Team not found")

        # Build feature vector using the feature computation pipeline
        from predictproval.features.compute import (
            SHORT_HALF_LIFE,
            LONG_HALF_LIFE,
            TIER_WEIGHTS,
            _get_team_stat_history,
            _get_h2h_record,
            compute_feature_vector,
        )
        from predictproval.features.time_decay import (
            compute_form_trend,
            compute_time_decayed_stat,
            compute_time_decayed_winrate,
        )
        from predictproval.db.models import EventTier
        from datetime import date

        ref_date = date.today()

        # Get map_id
        map_obj = (
            await session.execute(select(Map).where(Map.name.ilike(req.map_name)))
        ).scalar_one_or_none()

        map_id = map_obj.map_id if map_obj else None

        # Build features
        hist_a = await _get_team_stat_history(session, req.team_a_id, ref_date)
        hist_b = await _get_team_stat_history(session, req.team_b_id, ref_date)
        hist_a_map = await _get_team_stat_history(session, req.team_a_id, ref_date, map_id=map_id)
        hist_b_map = await _get_team_stat_history(session, req.team_b_id, ref_date, map_id=map_id)
        h2h_dates, h2h_wins = await _get_h2h_record(session, req.team_a_id, req.team_b_id, ref_date)

        tier_map = {
            "vct_international": 1.0,
            "vct_challengers": 0.6,
            "game_changers": 0.5,
            "tier3": 0.3,
        }

        features: dict[str, float | str] = {}

        for prefix, hist in [("a", hist_a), ("b", hist_b)]:
            for hl_name, hl in [("short", SHORT_HALF_LIFE), ("long", LONG_HALF_LIFE)]:
                features[f"{prefix}_rating_{hl_name}"] = compute_time_decayed_stat(
                    hist.dates, hist.ratings, ref_date, hl
                )
                features[f"{prefix}_adr_{hl_name}"] = compute_time_decayed_stat(
                    hist.dates, hist.adrs, ref_date, hl
                )
                features[f"{prefix}_kast_{hl_name}"] = compute_time_decayed_stat(
                    hist.dates, hist.kast_pcts, ref_date, hl
                )
                features[f"{prefix}_fkfd_{hl_name}"] = compute_time_decayed_stat(
                    hist.dates, hist.fk_fd_diffs, ref_date, hl
                )

        for prefix, hist_map in [("a", hist_a_map), ("b", hist_b_map)]:
            features[f"{prefix}_map_wr"] = compute_time_decayed_winrate(
                hist_map.dates, hist_map.map_wins, ref_date, SHORT_HALF_LIFE
            )

        features["h2h_wr"] = compute_time_decayed_winrate(h2h_dates, h2h_wins, ref_date, SHORT_HALF_LIFE)
        features["h2h_map_wr"] = 0.5
        features["h2h_count"] = float(len(h2h_dates))

        for prefix, hist in [("a", hist_a), ("b", hist_b)]:
            features[f"{prefix}_form_trend"] = compute_form_trend(hist.dates, hist.ratings, ref_date)
            streak = 0
            for w in hist.match_wins:
                if w:
                    streak += 1
                else:
                    break
            features[f"{prefix}_win_streak"] = float(streak)

        features["event_tier_weight"] = tier_map.get(req.event_tier, 0.3)
        features["map_pick"] = "decider"
        features["map_name"] = req.map_name
        features["a_region"] = team_a.region or "Unknown"
        features["b_region"] = team_b.region or "Unknown"

        # Predict
        import pandas as pd
        from catboost import Pool

        feature_df = pd.DataFrame([features])
        for col in ALL_FEATURES:
            if col not in feature_df.columns:
                feature_df[col] = 0.0

        cat_indices = [ALL_FEATURES.index(c) for c in ["map_pick", "map_name", "a_region", "b_region"]]
        for col in ["map_pick", "map_name", "a_region", "b_region"]:
            feature_df[col] = feature_df[col].astype(str)

        pool = Pool(feature_df[ALL_FEATURES], cat_features=cat_indices)
        probs = _model.predict_proba(pool)
        win_prob_a = float(probs[0][1])
        win_prob_b = 1.0 - win_prob_a
        confidence = abs(win_prob_a - 0.5) * 2  # 0 = coin flip, 1 = certain

    return PredictResponse(
        team_a_name=team_a.name,
        team_b_name=team_b.name,
        map_name=req.map_name,
        win_prob_a=round(win_prob_a, 4),
        win_prob_b=round(win_prob_b, 4),
        confidence=round(confidence, 4),
    )


# ── Static files (web UI) ────────────────────────────────────────────────────

if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
