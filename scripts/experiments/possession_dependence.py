"""Why the simulation is too wide, and what else its shape gets wrong.

A diagnostic: it adopts nothing and grades nothing. The pre-registered shape
test already measured that the simulation is 17% too wide and short of the key
numbers, and that correcting either made held-out prices worse. This answers
the question underneath that, which the handoff raises twice: are possessions
independent, and is a pooled per-drive statistic being compounded to describe
one game?

Three measurements, on 2012-2025:

1. **The pooling trap.** How much of the spread in drive outcomes is between
   games rather than within one. A drive distribution pooled over the league
   carries both, and compounding 22 of them counts the between-game part
   twenty-two times over.
2. **Dependence.** Whether one drive's points predict the next one's, for the
   same team and against the other, which is what game script would produce.
3. **The settled quantity's own shape.** How often a team is held under ten
   points, a game stays under thirty, or a margin lands on 3 or 7, against
   what the simulation says.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from browns_report.config import load_settings
from browns_report.ingest.corpus import Corpus
from browns_report.projections import backtest, drives, history, model
from browns_report.projections import simulation as sim

SEASONS = range(2012, 2026)


def main() -> None:
    settings = load_settings()
    corpus = Corpus(settings.data_dir / "corpus")
    cache = settings.data_dir / "derived"
    past = history.load(corpus, as_of=datetime(2026, 2, 20, tzinfo=timezone.utc),
                        cache_dir=cache, last_season=2025)
    games = past.games
    _, held = backtest.run(games, model.features(games, past.passers), last_test=2025)
    drive_rows = drives.cached_drives(corpus, list(range(history.FIRST_PBP_SEASON, 2026)), cache)
    rows = drive_rows[drive_rows["season"].isin(SEASONS)].copy()

    # 1. Between-game against within-game.
    per_game = rows.groupby(["game_id", "offense"])["points"].agg(["mean", "count", "var"])
    per_game = per_game[per_game["count"] >= 8]
    pooled = float(rows["points"].var())
    within = float(per_game["var"].mean())
    between = float(per_game["mean"].var() - per_game["var"].div(per_game["count"]).mean())
    print(f"drive points: pooled variance {pooled:.3f}, within a team-game {within:.3f}, "
          f"between team-games {max(between, 0):.3f} "
          f"({max(between, 0) / pooled:.1%} of the pooled figure)")
    drives_per_team = float(rows.groupby("game_id").size().mean() / 2)
    print(f"compounding {drives_per_team:.1f} pooled drives overstates a team's variance by "
          f"{drives_per_team * max(between, 0):.1f} points squared, against a within-game "
          f"total of {drives_per_team * within:.1f}")

    # 2. Dependence, drive to drive.
    ordered = rows.sort_values(["game_id", "drive"])
    ordered["next_same"] = ordered.groupby(["game_id", "offense"])["points"].shift(-1)
    ordered["next_any"] = ordered.groupby("game_id")["points"].shift(-1)
    same = ordered[["points", "next_same"]].dropna()
    any_side = ordered[["points", "next_any"]].dropna()
    print(f"a team's drive against its own next: r = {same['points'].corr(same['next_same']):+.3f} "
          f"({len(same):,} pairs)")
    print(f"a drive against the other side's reply: r = "
          f"{any_side['points'].corr(any_side['next_any']):+.3f} ({len(any_side):,} pairs)")
    halves = rows.assign(half=np.where(rows["qtr"] <= 2, 1, 2))
    by_half = halves.groupby(["game_id", "offense", "half"])["points"].sum().unstack()
    both = by_half.dropna()
    print(f"a team's first half against its second: r = {both[1].corr(both[2]):+.3f} "
          f"({len(both):,} team-games)")

    # 3. The settled quantities, simulation against reality.
    scored = held[np.isfinite(held["projected_margin"]) & held["result"].notna()
                  & held["season"].isin(SEASONS)]
    actual = {
        "team under 10 points": float(np.mean(np.concatenate([
            (games.loc[games["game_id"].isin(scored["game_id"]), "home_score"] < 10).to_numpy(),
            (games.loc[games["game_id"].isin(scored["game_id"]), "away_score"] < 10).to_numpy()]))),
        "total under 30": float((scored["total"] < 30).mean()),
        "total over 50": float((scored["total"] > 50).mean()),
        "margin of exactly 3": float((scored["result"].abs() == 3).mean()),
        "margin of exactly 7": float((scored["result"].abs() == 7).mean()),
    }
    simulated = {name: [] for name in actual}
    tables = {}
    sample = scored.sample(min(600, len(scored)), random_state=7)
    for row in sample.itertuples(index=False):
        if row.season not in tables:
            tables[row.season] = sim.Tables.fit(sim.table_window(drive_rows, row.season))
        home = (row.projected_total + row.projected_margin) / 2
        away = (row.projected_total - row.projected_margin) / 2
        game = sim.simulate(tables[row.season], home, away, game_id=row.game_id)
        margin, _ = sim.reshape(game.margin, row.projected_margin, 1.0, None)
        total, _ = sim.reshape(game.total, row.projected_total, 1.0, None)
        simulated["team under 10 points"].append(np.mean(
            np.concatenate([game.home_points < 10, game.away_points < 10])))
        simulated["total under 30"].append(np.mean(total < 30))
        simulated["total over 50"].append(np.mean(total > 50))
        simulated["margin of exactly 3"].append(np.mean(np.abs(margin) == 3))
        simulated["margin of exactly 7"].append(np.mean(np.abs(margin) == 7))
    print(f"\n{'quantity':<22}{'real':>8}{'simulated':>11}   (on {len(sample)} games)")
    for name, value in actual.items():
        print(f"{name:<22}{value:>8.3f}{np.mean(simulated[name]):>11.3f}")


if __name__ == "__main__":
    main()
    sys.exit(0)
