"""CatBoost model for match outcome prediction."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss

logger = logging.getLogger(__name__)

CATEGORICAL_FEATURES = ["map_pick", "map_name", "a_region", "b_region"]

NUMERIC_FEATURES = [
    "a_rating_short", "a_rating_long", "a_adr_short", "a_adr_long",
    "a_kast_short", "a_kast_long", "a_fkfd_short", "a_fkfd_long",
    "b_rating_short", "b_rating_long", "b_adr_short", "b_adr_long",
    "b_kast_short", "b_kast_long", "b_fkfd_short", "b_fkfd_long",
    "a_map_wr", "b_map_wr",
    "h2h_wr", "h2h_map_wr", "h2h_count",
    "a_form_trend", "b_form_trend",
    "a_win_streak", "b_win_streak",
    "event_tier_weight",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def prepare_dataframe(feature_vectors: list[dict], labels: list[bool]) -> pd.DataFrame:
    """Convert raw feature dicts + labels into a training DataFrame."""
    df = pd.DataFrame(feature_vectors)

    # Ensure all expected columns exist
    for col in ALL_FEATURES:
        if col not in df.columns:
            df[col] = 0.0 if col in NUMERIC_FEATURES else "Unknown"

    df["label"] = [int(l) for l in labels]

    # Convert categoricals to string type
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)

    return df[ALL_FEATURES + ["label"]]


def train_catboost(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    iterations: int = 1000,
    learning_rate: float = 0.05,
    depth: int = 6,
    l2_leaf_reg: float = 3.0,
    random_seed: int = 42,
) -> CatBoostClassifier:
    """Train a CatBoost classifier for match win prediction."""
    cat_feature_indices = [ALL_FEATURES.index(c) for c in CATEGORICAL_FEATURES]

    train_pool = Pool(
        train_df[ALL_FEATURES],
        label=train_df["label"],
        cat_features=cat_feature_indices,
    )

    eval_pool = None
    if val_df is not None:
        eval_pool = Pool(
            val_df[ALL_FEATURES],
            label=val_df["label"],
            cat_features=cat_feature_indices,
        )

    model = CatBoostClassifier(
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=random_seed,
        use_best_model=eval_pool is not None,
        verbose=100,
        cat_features=cat_feature_indices,
    )

    model.fit(
        train_pool,
        eval_set=eval_pool,
        early_stopping_rounds=50 if eval_pool else None,
    )

    return model


def evaluate_model(
    model: CatBoostClassifier,
    test_df: pd.DataFrame,
) -> dict[str, float]:
    """Evaluate model with log-loss, Brier score, and accuracy."""
    cat_feature_indices = [ALL_FEATURES.index(c) for c in CATEGORICAL_FEATURES]
    test_pool = Pool(
        test_df[ALL_FEATURES],
        cat_features=cat_feature_indices,
    )

    probs = model.predict_proba(test_pool)[:, 1]
    labels = test_df["label"].values

    ll = log_loss(labels, probs)
    bs = brier_score_loss(labels, probs)
    preds = (probs >= 0.5).astype(int)
    acc = float((preds == labels).mean())

    logger.info("Log-Loss: %.4f | Brier Score: %.4f | Accuracy: %.4f", ll, bs, acc)

    return {"log_loss": ll, "brier_score": bs, "accuracy": acc}


def save_model(model: CatBoostClassifier, path: str | Path) -> None:
    """Save trained model to disk."""
    model.save_model(str(path))
    logger.info("Model saved to %s", path)


def load_model(path: str | Path) -> CatBoostClassifier:
    """Load a trained CatBoost model."""
    model = CatBoostClassifier()
    model.load_model(str(path))
    return model
