"""Pre-registered test of availability in the spread model: state, not quality.

Written and committed before any result was seen (2026-09-30).

The handoff's rule is to add state before quality: a season-long rating cannot
know who is playing today. The projection already names the starting
quarterback. This asks whether the rest of the team's availability is worth
anything on top of it.

The feature is snaps, not names (`projections.availability`): each player
ruled out, counted by the share of his unit's snaps he had been taking, with
doubtful counted at 0.85 and questionable left out. Two forms:

    edge     one number, the two sides' missing snaps against each other
    split    offense and defense separately

Variants: production; production + edge; production + split.

Tuning window 2013-2015 (snap counts start in 2013, so this is as far back as
the feature exists). Confirmation window 2016-2025, run once. Adopt only if
held-out spread error falls with paired z >= 2.

One caveat, recorded before the result: training reads each week's final
injury file, while a Friday build reads it mid-week, before the inactive list
exists. A feature that wins here must then be checked on what a live build
actually has, which is the train/serve failure the handoff puts first.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from browns_report.config import load_settings
from browns_report.ingest.corpus import Corpus
from browns_report.projections import availability, history, model

FIRST_SNAP_SEASON = 2013
TUNING = range(FIRST_SNAP_SEASON, 2016)
CONFIRMATION = range(2016, 2026)
Z_ADOPT = 2.0


def errors(games, frame, features, seasons):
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
    seasons = list(range(FIRST_SNAP_SEASON, 2027))
    past = history.load(corpus, as_of=datetime(2026, 2, 20, tzinfo=timezone.utc),
                        cache_dir=settings.data_dir / "derived", last_season=2025)
    games = past.games
    base = model.features(games, past.passers)
    out = availability.missing(corpus.read("injuries", seasons, refresh=False),
                               corpus.read("snap_counts", seasons, refresh=False),
                               corpus.read("players", refresh=False))
    edges = out.edge(games)
    frame = base.assign(availability=edges["edge"],
                        availability_offense=edges["offense_edge"],
                        availability_defense=edges["defense_edge"])
    # Over the seasons this feature exists for: the frame reaches back to 1999,
    # where it is zero because nobody published a snap count.
    measured = (games["season"] >= FIRST_SNAP_SEASON).to_numpy() & games["finished"].to_numpy()
    out_per_team = (edges["home_offense"] + edges["home_defense"])[measured]
    print(f"games with anybody ruled out: {(out_per_team > 0).mean():.1%}; "
          f"mean snaps out per team {out_per_team.mean():.2f}")

    variants = {
        "production": model.SPREAD_FEATURES,
        "edge": model.SPREAD_FEATURES + ("availability",),
        "split": model.SPREAD_FEATURES + ("availability_offense", "availability_defense"),
    }
    report = {"tuning": {}}
    for name, features in variants.items():
        score = float(errors(games, frame, features, TUNING).mean())
        report["tuning"][name] = score
        print(f"tuning  {name:12s} spread {score:.4f}")

    best = min(variants, key=lambda name: report["tuning"][name])
    if best == "production":
        report["decision"] = "the current model won the tuning window; no availability feature"
        print("confirm: the current model won the tuning window; not run")
    else:
        current = errors(games, frame, variants["production"], CONFIRMATION)
        candidate = errors(games, frame, variants[best], CONFIRMATION)
        d = candidate - current
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        z = -float(d.mean()) / se
        report["decision"] = {"variant": best, "current": float(current.mean()),
                              "candidate": float(candidate.mean()), "change": float(d.mean()),
                              "se": se, "z": z, "games": int(len(d)),
                              "adopt": bool(z >= Z_ADOPT)}
        print(f"confirm {best}: {current.mean():.4f} -> {candidate.mean():.4f} "
              f"(change {d.mean():+.4f}, se {se:.4f}, z {z:.2f}, {len(d)} games) -> "
              f"{'ADOPT' if z >= Z_ADOPT else 'do not adopt'}")
    out_path.write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("availability_result.json"))
