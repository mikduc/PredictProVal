"""Interactive demo of PredictProVal feature engineering."""

from datetime import date

from predictproval.features.time_decay import (
    compute_form_trend,
    compute_time_decayed_stat,
    compute_time_decayed_winrate,
)


def main():
    print("=" * 60)
    print("  PredictProVal - Feature Engineering Demo")
    print("=" * 60)

    # Simulate Sentinels' recent Rating 2.0 history
    match_dates = [
        date(2026, 3, 15),  # Old match
        date(2026, 4, 5),
        date(2026, 4, 12),
        date(2026, 4, 20),
        date(2026, 4, 26),
        date(2026, 5, 3),
        date(2026, 5, 10),  # Most recent (SEN vs NRG)
    ]
    ratings = [1.05, 1.12, 0.98, 1.08, 1.15, 1.22, 0.95]

    ref_date = date(2026, 5, 13)  # Today

    print()
    print("[Team: Sentinels]")
    print(f"  Raw Ratings (last 7 matches): {ratings}")
    print()

    # Short-term (recent form, half-life 35 days)
    short = compute_time_decayed_stat(match_dates, ratings, ref_date, half_life_days=35.0)
    print(f"  Time-Decayed Rating (short-term, HL=35d): {short:.4f}")

    # Long-term (baseline, half-life 139 days)
    long = compute_time_decayed_stat(match_dates, ratings, ref_date, half_life_days=139.0)
    print(f"  Time-Decayed Rating (long-term, HL=139d): {long:.4f}")

    # Simple average for comparison
    avg = sum(ratings) / len(ratings)
    print(f"  Simple Average (no decay):               {avg:.4f}")
    print()
    print("  --> Short-term is pulled DOWN by the most recent 0.95 game")
    print("  --> Long-term is more stable (less recency-biased)")

    # === Win Rate Demo ===
    print()
    print("-" * 60)
    wins = [True, True, False, True, True, True, False]
    labels = ["W" if w else "L" for w in wins]
    print(f"  W/L Sequence: {labels}")
    print()

    wr_short = compute_time_decayed_winrate(match_dates, wins, ref_date, half_life_days=35.0)
    wr_long = compute_time_decayed_winrate(match_dates, wins, ref_date, half_life_days=139.0)
    plain_wr = sum(wins) / len(wins)

    print(f"  Time-Decayed Win Rate (short):  {wr_short:.4f}")
    print(f"  Time-Decayed Win Rate (long):   {wr_long:.4f}")
    print(f"  Plain Win Rate:                 {plain_wr:.4f}")
    print()
    print("  --> Recent loss on 5/10 pulls short-term WR below plain average")

    # === Form Trend ===
    print()
    print("-" * 60)
    slope = compute_form_trend(match_dates, ratings, ref_date, window=7)
    print(f"  Form Trend (rating slope): {slope:.6f}")
    if slope > 0:
        print("  --> Team is IMPROVING")
    else:
        print("  --> Team is DECLINING (recent dip)")

    # === Comparison: SEN vs EG ===
    print()
    print("=" * 60)
    print("  HEAD-TO-HEAD PREDICTION SCENARIO")
    print("  SEN vs EG on Pearl (EG pick) - May 13, 2026")
    print("=" * 60)

    # EG simulated data
    eg_dates = [
        date(2026, 3, 20),
        date(2026, 4, 8),
        date(2026, 4, 15),
        date(2026, 4, 22),
        date(2026, 5, 1),
        date(2026, 5, 8),
        date(2026, 5, 12),  # EG just beat SEN
    ]
    eg_ratings = [1.00, 1.08, 1.05, 1.10, 1.18, 1.15, 1.26]
    eg_wins = [False, True, True, True, True, True, True]

    eg_short = compute_time_decayed_stat(eg_dates, eg_ratings, ref_date, half_life_days=35.0)
    eg_long = compute_time_decayed_stat(eg_dates, eg_ratings, ref_date, half_life_days=139.0)
    eg_wr = compute_time_decayed_winrate(eg_dates, eg_wins, ref_date, half_life_days=35.0)
    eg_trend = compute_form_trend(eg_dates, eg_ratings, ref_date, window=7)

    print()
    print(f"  {'Metric':<35} {'SEN':>8} {'EG':>8}")
    print(f"  {'-'*35} {'---':>8} {'---':>8}")
    print(f"  {'Rating (short-term)':<35} {short:>8.4f} {eg_short:>8.4f}")
    print(f"  {'Rating (long-term)':<35} {long:>8.4f} {eg_long:>8.4f}")
    print(f"  {'Win Rate (decayed)':<35} {wr_short:>8.4f} {eg_wr:>8.4f}")
    print(f"  {'Form Trend':<35} {slope:>8.4f} {eg_trend:>8.4f}")
    print()

    # Naive signal
    if eg_short > short and eg_wr > wr_short:
        print("  SIGNAL: EG has edge (higher rating + win rate)")
    else:
        print("  SIGNAL: Too close to call from these features alone")

    print()
    print("  In production: all 36 features feed into CatBoost model")
    print("  for a calibrated probability estimate (e.g., EG 62% - SEN 38%)")
    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
