"""Predict: Karmine Corp vs GIANTX on Haven."""
import asyncio
import json
import numpy as np
from datetime import date, datetime
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from sqlalchemy import select, and_
from predictproval.db.session import get_session
from predictproval.db.models import (
    Match, MapResult, PlayerMapStats, Team, Map, MatchFeatureVector,
)
from predictproval.features.compute import (
    _get_team_stat_history, _get_h2h_record,
    compute_time_decayed_stat, compute_time_decayed_winrate,
    compute_form_trend,
    SHORT_HALF_LIFE, LONG_HALF_LIFE,
)

console = Console()

NUMERIC_FEATURES = [
    "a_rating_short", "a_rating_long", "a_adr_short", "a_adr_long",
    "a_kast_short", "a_kast_long", "a_fkfd_short", "a_fkfd_long",
    "a_map_wr", "a_form_trend", "a_win_streak",
    "b_rating_short", "b_rating_long", "b_adr_short", "b_adr_long",
    "b_kast_short", "b_kast_long", "b_fkfd_short", "b_fkfd_long",
    "b_map_wr", "b_form_trend", "b_win_streak",
    "h2h_wr", "h2h_map_wr", "h2h_count", "event_tier_weight",
]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


async def predict():
    async with get_session() as session:
        # ── Look up teams and map ────────────────────────────────────────
        kc = (await session.execute(
            select(Team).where(Team.team_id == 22)
        )).scalar_one()
        gx = (await session.execute(
            select(Team).where(Team.team_id == 24)
        )).scalar_one()
        haven = (await session.execute(
            select(Map).where(Map.map_id == 2)
        )).scalar_one()

        console.print(Panel(
            f"[bold cyan]{kc.name}[/bold cyan] vs [bold red]{gx.name}[/bold red]  •  Map: [yellow]{haven.name}[/yellow]",
            title="🎯 Pre-Match Prediction",
            subtitle="PredictProVal",
        ))

        ref_date = date.today()

        # ── 1. Train quick model on existing feature vectors ─────────
        fv_q = select(MatchFeatureVector)
        all_fvs = (await session.execute(fv_q)).scalars().all()

        X_train, y_train = [], []
        for fv in all_fvs:
            row = [fv.features.get(f, 0.0) for f in NUMERIC_FEATURES]
            if any(v is None for v in row):
                continue
            X_train.append([float(v) if v is not None else 0.0 for v in row])
            y_train.append(1.0 if fv.label else 0.0)

        X_train = np.array(X_train)
        y_train = np.array(y_train)

        # Standardize
        mu = X_train.mean(axis=0)
        sigma = X_train.std(axis=0) + 1e-8
        X_std = (X_train - mu) / sigma

        # Train logistic regression via gradient descent
        n_features = X_std.shape[1]
        w = np.zeros(n_features)
        b = 0.0
        lr = 0.05
        for _ in range(2000):
            z = X_std @ w + b
            pred = sigmoid(z)
            grad_w = X_std.T @ (pred - y_train) / len(y_train) + 0.01 * w
            grad_b = (pred - y_train).mean()
            w -= lr * grad_w
            b -= lr * grad_b

        train_acc = ((sigmoid(X_std @ w + b) > 0.5) == y_train).mean()
        console.print(f"[dim]Logistic model trained on {len(y_train)} maps (train acc: {train_acc:.1%})[/dim]\n")

        # ── 2. Compute features for KC vs GX on Haven ────────────────
        team_a_id, team_b_id = kc.team_id, gx.team_id
        map_id = haven.map_id

        hist_a = await _get_team_stat_history(session, team_a_id, ref_date)
        hist_b = await _get_team_stat_history(session, team_b_id, ref_date)
        hist_a_map = await _get_team_stat_history(session, team_a_id, ref_date, map_id=map_id)
        hist_b_map = await _get_team_stat_history(session, team_b_id, ref_date, map_id=map_id)
        h2h_dates, h2h_wins = await _get_h2h_record(session, team_a_id, team_b_id, ref_date)
        h2h_map_dates, h2h_map_wins = await _get_h2h_record(
            session, team_a_id, team_b_id, ref_date, map_id=map_id
        )

        features = {}
        for prefix, hist in [("a", hist_a), ("b", hist_b)]:
            for hl_name, hl in [("short", SHORT_HALF_LIFE), ("long", LONG_HALF_LIFE)]:
                features[f"{prefix}_rating_{hl_name}"] = compute_time_decayed_stat(
                    hist.dates, hist.ratings, ref_date, hl)
                features[f"{prefix}_adr_{hl_name}"] = compute_time_decayed_stat(
                    hist.dates, hist.adrs, ref_date, hl)
                features[f"{prefix}_kast_{hl_name}"] = compute_time_decayed_stat(
                    hist.dates, hist.kast_pcts, ref_date, hl)
                features[f"{prefix}_fkfd_{hl_name}"] = compute_time_decayed_stat(
                    hist.dates, hist.fk_fd_diffs, ref_date, hl)

        for prefix, hist_map in [("a", hist_a_map), ("b", hist_b_map)]:
            features[f"{prefix}_map_wr"] = compute_time_decayed_winrate(
                hist_map.dates, hist_map.map_wins, ref_date, SHORT_HALF_LIFE)

        features["h2h_wr"] = compute_time_decayed_winrate(
            h2h_dates, h2h_wins, ref_date, SHORT_HALF_LIFE)
        features["h2h_map_wr"] = compute_time_decayed_winrate(
            h2h_map_dates, h2h_map_wins, ref_date, SHORT_HALF_LIFE)
        features["h2h_count"] = float(len(h2h_dates))

        features["a_form_trend"] = compute_form_trend(
            hist_a.dates, hist_a.ratings, ref_date, window=10)
        features["b_form_trend"] = compute_form_trend(
            hist_b.dates, hist_b.ratings, ref_date, window=10)

        for prefix, hist in [("a", hist_a), ("b", hist_b)]:
            streak = 0
            for w_ in hist.match_wins:
                if w_:
                    streak += 1
                else:
                    break
            features[f"{prefix}_win_streak"] = float(streak)

        features["event_tier_weight"] = 1.0  # EWC qualifier = international tier

        # ── 3. Show feature comparison ───────────────────────────────
        t = Table(title="📊 Feature Comparison")
        t.add_column("Feature", style="cyan", width=22)
        t.add_column(kc.name, style="green", justify="right", width=14)
        t.add_column(gx.name, style="red", justify="right", width=14)
        t.add_column("Edge", justify="center", width=16)

        feature_pairs = [
            ("Rating (recent)", "a_rating_short", "b_rating_short"),
            ("Rating (baseline)", "a_rating_long", "b_rating_long"),
            ("ADR (recent)", "a_adr_short", "b_adr_short"),
            ("ADR (baseline)", "a_adr_long", "b_adr_long"),
            ("KAST% (recent)", "a_kast_short", "b_kast_short"),
            ("KAST% (baseline)", "a_kast_long", "b_kast_long"),
            ("FK-FD diff (recent)", "a_fkfd_short", "b_fkfd_short"),
            ("FK-FD diff (base)", "a_fkfd_long", "b_fkfd_long"),
            ("Haven win rate", "a_map_wr", "b_map_wr"),
            ("Form trend", "a_form_trend", "b_form_trend"),
            ("Win streak", "a_win_streak", "b_win_streak"),
        ]

        for label, fa, fb in feature_pairs:
            va, vb = features.get(fa, 0.0), features.get(fb, 0.0)
            if va > vb + 0.001:
                edge = f"[green]◀ {kc.name}[/green]"
            elif vb > va + 0.001:
                edge = f"[red]{gx.name} ▶[/red]"
            else:
                edge = "[yellow]≈ Even[/yellow]"
            t.add_row(label, f"{va:.3f}", f"{vb:.3f}", edge)

        t.add_row("H2H win rate", f"{features['h2h_wr']:.3f}", f"{1-features['h2h_wr']:.3f}",
                  f"[green]◀ {kc.name}[/green]" if features['h2h_wr'] > 0.5
                  else f"[red]{gx.name} ▶[/red]" if features['h2h_wr'] < 0.5
                  else "[yellow]≈ Even[/yellow]")
        t.add_row("H2H on Haven", f"{features['h2h_map_wr']:.3f}", f"{1-features['h2h_map_wr']:.3f}",
                  f"[green]◀ {kc.name}[/green]" if features['h2h_map_wr'] > 0.5
                  else f"[red]{gx.name} ▶[/red]" if features['h2h_map_wr'] < 0.5
                  else "[yellow]≈ Even[/yellow]")
        t.add_row("H2H matches", f"{features['h2h_count']:.0f}", "", "[dim]—[/dim]")
        console.print(t)
        console.print()

        # ── 4. Show recent player stats ──────────────────────────────
        for team, team_id, color in [(kc, team_a_id, "green"), (gx, team_b_id, "red")]:
            # Get most recent match for this team
            recent_q = (
                select(Match)
                .where((Match.team_a_id == team_id) | (Match.team_b_id == team_id))
                .order_by(Match.match_date.desc())
                .limit(1)
            )
            recent_match = (await session.execute(recent_q)).scalar_one_or_none()
            if not recent_match:
                continue

            # Get player stats from that match
            mr_q = select(MapResult).where(MapResult.match_id == recent_match.match_id)
            map_results = (await session.execute(mr_q)).scalars().all()
            if not map_results:
                continue

            pt = Table(title=f"[{color}]{team.name}[/{color}] — Last Match Roster")
            pt.add_column("Player", style="cyan")
            pt.add_column("Avg Rating", justify="right")
            pt.add_column("Avg ACS", justify="right")
            pt.add_column("Avg ADR", justify="right")
            pt.add_column("Avg KAST%", justify="right")

            from sqlalchemy import func as sqlfunc
            roster_q = (
                select(
                    PlayerMapStats.player_id,
                    sqlfunc.avg(PlayerMapStats.rating).label("r"),
                    sqlfunc.avg(PlayerMapStats.acs).label("a"),
                    sqlfunc.avg(PlayerMapStats.adr).label("d"),
                    sqlfunc.avg(PlayerMapStats.kast_pct).label("k"),
                )
                .where(
                    and_(
                        PlayerMapStats.map_result_id.in_([mr.map_result_id for mr in map_results]),
                        PlayerMapStats.team_id == team_id,
                    )
                )
                .group_by(PlayerMapStats.player_id)
                .order_by(sqlfunc.avg(PlayerMapStats.rating).desc())
            )
            roster = (await session.execute(roster_q)).all()
            for row in roster:
                from predictproval.db.models import Player
                p = (await session.execute(select(Player).where(Player.player_id == row.player_id))).scalar_one()
                pt.add_row(p.ign, f"{row.r:.2f}", f"{row.a:.0f}", f"{row.d:.0f}", f"{row.k:.0f}")
            console.print(pt)
        console.print()

        # ── 5. Make prediction ───────────────────────────────────────
        x_pred = np.array([[features.get(f, 0.0) for f in NUMERIC_FEATURES]])
        x_pred_std = (x_pred - mu) / sigma
        prob_a = sigmoid(x_pred_std @ w + b)[0]
        prob_b = 1.0 - prob_a

        console.print(Panel(
            f"[bold green]{kc.name}[/bold green]: [bold]{prob_a:.1%}[/bold]   vs   "
            f"[bold red]{gx.name}[/bold red]: [bold]{prob_b:.1%}[/bold]\n\n"
            + (f"[bold green]▶ Predicted winner: {kc.name}[/bold green]" if prob_a > prob_b
               else f"[bold red]▶ Predicted winner: {gx.name}[/bold red]")
            + f"\n[dim]Confidence: {abs(prob_a - 0.5) * 200:.0f}% | Map: {haven.name} | Model: Logistic Regression (n={len(y_train)})[/dim]",
            title="🏆 PREDICTION",
            border_style="bold yellow",
        ))


if __name__ == "__main__":
    asyncio.run(predict())
