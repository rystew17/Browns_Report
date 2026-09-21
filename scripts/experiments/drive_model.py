"""Pre-registered test of the drive-level model against the current game model.

Written and committed before any result was seen (2026-09-21).

Question: do drive-level team ratings (`projections.drives`) improve held-out
spread or total error over the current model?

Variants (12), all walked forward and fitted on earlier seasons only:
    rate            0.005, 0.01, 0.02 per drive
    garbage time    kept, or dropped (`competitive_only`)
    structure       "add":     the drive figure joins the current features
                    "replace": it replaces Elo strength (spread) or the
                               points-per-game scoring rating (total)

Tuning window 2012-2015: the variant with the lowest spread error is chosen for
spread, the lowest total error for total. If the current model beats every
variant on a target in this window, that target stops here: no drive model.

Confirmation window 2016-2025, run once: the chosen variant against the current
model, game by game. Adopt for a target only if its error falls with z >= 2
(paired, per game) and the other target's error does not rise with z >= 1.

Nothing else is tried after the confirmation is seen. A near miss is reported
as a near miss.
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
from browns_report.projections import drives, history, model

TUNING = range(2012, 2016)
CONFIRMATION = range(2016, 2026)
RATES = (0.005, 0.01, 0.02)
Z_ADOPT = 2.0
Z_HARM = 1.0


def held_out_errors(games, frame, spread_features, total_features, seasons):
    """Per-game absolute errors for spread and total, each season fitted on earlier ones."""
    finished = games["finished"].to_numpy(dtype=bool)
    season = games["season"].to_numpy()
    spread_err, total_err, ids = [], [], []
    for year in seasons:
        rows = model.training_rows(games, before_season=year)
        target = finished & (season == year)
        spread = model.fit_ridge(frame.loc[rows, list(spread_features)].to_numpy(),
                                 games.loc[rows, "result"].to_numpy(), spread_features,
                                 alpha=model.SPREAD_ALPHA, intercept=False)
        total = model.fit_ridge(frame.loc[rows, list(total_features)].to_numpy(),
                                games.loc[rows, "total"].to_numpy(), total_features,
                                alpha=model.TOTAL_ALPHA, intercept=True)
        spread_err.append(np.abs(games.loc[target, "result"].to_numpy()
                                 - spread.predict(frame.loc[target, list(spread_features)].to_numpy())))
        total_err.append(np.abs(games.loc[target, "total"].to_numpy()
                                - total.predict(frame.loc[target, list(total_features)].to_numpy())))
        ids.extend(games.loc[target, "game_id"])
    return np.concatenate(spread_err), np.concatenate(total_err), ids


def structure(kind):
    if kind == "add":
        return (model.SPREAD_FEATURES + ("drive_margin",), model.TOTAL_FEATURES + ("drive_total",))
    return (tuple("drive_margin" if f == "strength" else f for f in model.SPREAD_FEATURES),
            tuple("drive_total" if f == "scoring" else f for f in model.TOTAL_FEATURES))


def paired(new, old):
    d = new - old
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def main(out_path: Path) -> None:
    settings = load_settings()
    corpus = Corpus(settings.data_dir / "corpus")
    cache = settings.data_dir / "derived"
    past = history.load(corpus, as_of=datetime(2026, 2, 20, tzinfo=timezone.utc),
                        cache_dir=cache, last_season=2025)
    games = past.games
    base = model.features(games, past.passers)
    drive_rows = drives.cached_drives(corpus, list(range(history.FIRST_PBP_SEASON, 2026)), cache)

    report = {"variants": {}}
    base_s, base_t, _ = held_out_errors(games, base, model.SPREAD_FEATURES,
                                        model.TOTAL_FEATURES, TUNING)
    report["tuning_current"] = {"spread": base_s.mean(), "total": base_t.mean()}
    frames = {}
    for rate, competitive in itertools.product(RATES, (False, True)):
        walk = drives.walk(games, drive_rows,
                           drives.DriveParams(rate=rate, competitive_only=competitive))
        frame = base.assign(drive_margin=walk.margin, drive_total=walk.total)
        frames[(rate, competitive)] = frame
        for kind in ("add", "replace"):
            sf, tf = structure(kind)
            s, t, _ = held_out_errors(games, frame, sf, tf, TUNING)
            report["variants"][f"{rate}|{competitive}|{kind}"] = {"spread": s.mean(), "total": t.mean()}
            garbage = "dropped" if competitive else "kept   "
            print(f"tuning  rate {rate:<6} garbage {garbage} {kind:8s} "
                  f"spread {s.mean():.4f}  total {t.mean():.4f}")
    print(f"tuning  current model                          "
          f"spread {base_s.mean():.4f}  total {base_t.mean():.4f}")

    chosen = {}
    for target in ("spread", "total"):
        name, scores = min(report["variants"].items(), key=lambda kv: kv[1][target])
        chosen[target] = name if scores[target] < report["tuning_current"][target] else None
    report["chosen"] = chosen
    print("chosen:", chosen)

    cur_s, cur_t, ids = held_out_errors(games, base, model.SPREAD_FEATURES,
                                        model.TOTAL_FEATURES, CONFIRMATION)
    played = games.set_index("game_id").loc[ids]
    report["confirmation_current"] = {
        "spread": cur_s.mean(), "total": cur_t.mean(),
        "market_spread": float(np.abs(played["result"] - played["spread_line"]).mean()),
        "market_total": float(np.abs(played["total"] - played["total_line"]).mean()),
        "games": len(ids)}
    report["decision"] = {}
    for target, name in chosen.items():
        if name is None:
            report["decision"][target] = "current model won the tuning window; no drive model"
            print(f"confirm {target}: current model won the tuning window; not run")
            continue
        rate, competitive, kind = name.split("|")
        frame = frames[(float(rate), competitive == "True")]
        sf, tf = structure(kind)
        new_s, new_t, _ = held_out_errors(games, frame, sf, tf, CONFIRMATION)
        if target == "spread":
            (gain, se), (other, other_se) = paired(new_s, cur_s), paired(new_t, cur_t)
        else:
            (gain, se), (other, other_se) = paired(new_t, cur_t), paired(new_s, cur_s)
        z_gain = -gain / se
        z_harm = other / other_se
        adopt = z_gain >= Z_ADOPT and z_harm < Z_HARM
        report["decision"][target] = {
            "variant": name, "spread": new_s.mean(), "total": new_t.mean(),
            "change": gain, "se": se, "z": z_gain, "other_change": other, "other_z": z_harm,
            "adopt": adopt}
        print(f"confirm {target}: {name}  change {gain:+.4f} (se {se:.4f}, z {z_gain:.2f})  "
              f"other target {other:+.4f} (z {z_harm:.2f})  -> {'ADOPT' if adopt else 'do not adopt'}")
    print("confirmation current:",
          {k: round(v, 4) for k, v in report["confirmation_current"].items()})
    out_path.write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("drive_model_result.json"))
