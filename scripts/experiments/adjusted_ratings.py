"""Pre-registered test of opponent-adjusted team ratings in the spread model.

Written and committed before any result was seen (2026-09-30).

Why this and not something else: handing the model perfect knowledge of each
team's rest-of-season quality takes held-out spread error from 10.166 to
10.047 (`saturation.py`, z 3.4). Team strength is not saturated here, unlike
baseball, so a better rating is worth trying, and 10.047 is what a perfect one
would be worth.

Candidates, all walked forward and refitted weekly on earlier games only
(`projections.adjusted`):

    margin   a ridge fit on final margins, solving for every team at once, so
             a hard schedule is not read as a weak team
    epa      the same fit on expected points added per play, each offense
             against the defense it faced

Settings tried for each, in the tuning window only: penalty 25, 100 or 400,
half-life 272 games (one season) or 544 (two).

Variants: production; production + the best margin rating; production + the
best EPA ratings; production + both; and the best margin rating in place of
Elo strength.

Tuning window 2012-2015 picks the settings and then the variant on spread
error. If production wins, it stops there. Confirmation window 2016-2025, run
once: adopt only if held-out spread error falls with paired z >= 2. Totals are
not touched by any of this and are not graded.
"""

from __future__ import annotations

import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from browns_report.config import load_settings
from browns_report.ingest.corpus import Corpus
from browns_report.projections import adjusted, history, model, team_games

TUNING = range(2012, 2016)
CONFIRMATION = range(2016, 2026)
PENALTIES = (25.0, 100.0, 400.0)
HALF_LIVES = (272.0, 544.0)
Z_ADOPT = 2.0


def errors(games, frame, features, seasons):
    """Per-game absolute spread error, each season fitted on earlier ones."""
    finished = games["finished"].to_numpy(dtype=bool)
    season = games["season"].to_numpy()
    out = []
    for year in seasons:
        rows = model.training_rows(games, before_season=year)
        target = finished & (season == year)
        fit = model.fit_ridge(frame.loc[rows, list(features)].to_numpy(),
                              games.loc[rows, "result"].to_numpy(), features,
                              alpha=model.SPREAD_ALPHA, intercept=False)
        out.append(np.abs(games.loc[target, "result"].to_numpy()
                          - fit.predict(frame.loc[target, list(features)].to_numpy())))
    return np.concatenate(out)


def main(out_path: Path) -> None:
    settings = load_settings()
    corpus = Corpus(settings.data_dir / "corpus")
    cache = settings.data_dir / "derived"
    past = history.load(corpus, as_of=datetime(2026, 2, 20, tzinfo=timezone.utc),
                        cache_dir=cache, last_season=2025)
    games = past.games
    base = model.features(games, past.passers)
    rows = team_games.per_play(team_games.cached_team_games(
        corpus, list(range(history.FIRST_PBP_SEASON, 2026)), cache))

    report = {"tuning": {}}
    production = errors(games, base, model.SPREAD_FEATURES, TUNING)
    report["tuning_current"] = float(production.mean())
    print(f"tuning  current model                       spread {production.mean():.4f}")

    columns, scores = {}, {}
    for kind, penalty, half_life in itertools.product(("margin", "epa"), PENALTIES, HALF_LIVES):
        params = adjusted.AdjustedParams(penalty=penalty, half_life=half_life)
        if kind == "margin":
            values = adjusted.margin_ratings(games, params).edge
        else:
            values = adjusted.epa_edge(adjusted.epa_ratings(games, rows, params))
        name = f"{kind}_{penalty:g}_{half_life:g}"
        columns[name] = values
        frame = base.assign(**{kind: values})
        error = errors(games, frame, model.SPREAD_FEATURES + (kind,), TUNING)
        scores[name] = float(error.mean())
        print(f"tuning  {kind:7s} penalty {penalty:<6g} half-life {half_life:<5g} "
              f"spread {error.mean():.4f}")
    report["tuning"] = scores

    best = {kind: min((n for n in scores if n.startswith(kind)), key=lambda n: scores[n])
            for kind in ("margin", "epa")}
    frame = base.assign(margin=columns[best["margin"]], epa=columns[best["epa"]])
    variants = {
        "margin": model.SPREAD_FEATURES + ("margin",),
        "epa": model.SPREAD_FEATURES + ("epa",),
        "both": model.SPREAD_FEATURES + ("margin", "epa"),
        "instead_of_elo": tuple("margin" if f == "strength" else f for f in model.SPREAD_FEATURES),
    }
    variant_scores = {name: float(errors(games, frame, features, TUNING).mean())
                      for name, features in variants.items()}
    for name, score in variant_scores.items():
        print(f"tuning  variant {name:15s} spread {score:.4f}")
    report["best_settings"] = best
    report["variant_tuning"] = variant_scores

    choice = min(variant_scores, key=variant_scores.get)
    if variant_scores[choice] >= report["tuning_current"]:
        report["decision"] = "the current model won the tuning window; no adjusted rating"
        print("confirm: the current model won the tuning window; not run")
    else:
        current = errors(games, base, model.SPREAD_FEATURES, CONFIRMATION)
        candidate = errors(games, frame, variants[choice], CONFIRMATION)
        d = candidate - current
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        z = -float(d.mean()) / se
        report["decision"] = {
            "variant": choice, "settings": best, "current": float(current.mean()),
            "candidate": float(candidate.mean()), "change": float(d.mean()), "se": se, "z": z,
            "games": int(len(d)), "adopt": bool(z >= Z_ADOPT)}
        print(f"confirm {choice}: {current.mean():.4f} -> {candidate.mean():.4f} "
              f"(change {d.mean():+.4f}, se {se:.4f}, z {z:.2f}, {len(d)} games) -> "
              f"{'ADOPT' if z >= Z_ADOPT else 'do not adopt'}")
    out_path.write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("adjusted_ratings_result.json"))
