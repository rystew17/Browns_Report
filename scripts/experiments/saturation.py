"""Is team strength saturated? A diagnostic, not a candidate model.

Written 2026-09-30, after the Guardians handoff corrected its own "ceiling"
section twice.

Two questions, both measured on held-out seasons 2012-2025:

1. How often does a leave-one-out oracle pick the winner, against the model,
   the closing line and "the home team wins"? The oracle knows each team's
   point differential over the rest of its season and nothing about the game.
   Its earlier, leaky version read each game's own result back out of the
   record it judged by.

2. Does handing the model that oracle's knowledge improve it? Season quality
   for both teams joins the spread features and the whole walk-forward fit is
   rerun. Nothing here can ever be adopted -- at projection time no one knows
   the rest of the season -- so this is a diagnostic: if perfect season-long
   quality adds nothing, team strength is saturated, and further gains have to
   come from what is specific to the game (who is starting, who is out, the
   weather).

Reported with paired standard errors. No adoption rule, because nothing here
is adoptable.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from browns_report.config import load_settings
from browns_report.ingest.corpus import Corpus
from browns_report.projections import backtest, history, model

SEASONS = range(2012, 2026)


def main(out_path: Path) -> None:
    settings = load_settings()
    corpus = Corpus(settings.data_dir / "corpus")
    past = history.load(corpus, as_of=datetime(2026, 2, 20, tzinfo=timezone.utc),
                        cache_dir=settings.data_dir / "derived", last_season=2025)
    games = past.games
    frame = model.features(games, past.passers)
    summary, held = backtest.run(games, frame, last_test=2025)

    table = backtest.oracle(games, held)
    print(table.round(2).to_string(index=False))
    overall = {name: float(table[name].mul(table["games"]).sum() / table["games"].sum())
               for name in ("baseline", "oracle", "model", "market")}
    print("all seasons:", {k: round(v, 2) for k, v in overall.items()})

    # The oracle's knowledge, handed to the model.
    quality = backtest.season_quality(games).set_index(["game_id", "team"])["others"]
    home = [quality.get((g, t), 0.0) for g, t in zip(games["game_id"], games["home_team"])]
    away = [quality.get((g, t), 0.0) for g, t in zip(games["game_id"], games["away_team"])]
    knowing = frame.assign(season_quality=np.array(home) - np.array(away))
    features = model.SPREAD_FEATURES + ("season_quality",)

    finished = games["finished"].to_numpy(dtype=bool)
    season = games["season"].to_numpy()
    plain, informed, results = [], [], []
    for year in SEASONS:
        rows = model.training_rows(games, before_season=year)
        target = finished & (season == year)
        base = model.fit_spread(frame, games, rows)
        rich = model.fit_ridge(knowing.loc[rows, list(features)].to_numpy(),
                               games.loc[rows, "result"].to_numpy(), features,
                               alpha=model.SPREAD_ALPHA, intercept=False)
        actual = games.loc[target, "result"].to_numpy()
        plain.append(np.abs(actual - base.predict(frame.loc[target, list(model.SPREAD_FEATURES)].to_numpy())))
        informed.append(np.abs(actual - rich.predict(knowing.loc[target, list(features)].to_numpy())))
        results.append(actual)
    plain, informed = np.concatenate(plain), np.concatenate(informed)
    gain = plain - informed
    se = float(gain.std(ddof=1) / np.sqrt(len(gain)))
    print(f"spread error: model {plain.mean():.4f}, model + season quality {informed.mean():.4f}, "
          f"gain {gain.mean():+.4f} (se {se:.4f}, z {gain.mean() / se:.2f}) over {len(gain)} games")
    print(f"the closing line, for scale: {summary.market_spread_error:.4f}")
    out_path.write_text(json.dumps({
        "oracle_by_season": table.to_dict("records"), "overall": overall,
        "spread_error": {"model": plain.mean(), "model_plus_season_quality": informed.mean(),
                         "gain": gain.mean(), "se": se, "z": gain.mean() / se,
                         "games": len(gain), "market": summary.market_spread_error},
    }, indent=2, default=float))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("saturation_result.json"))
