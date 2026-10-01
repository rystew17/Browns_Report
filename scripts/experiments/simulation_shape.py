"""Pre-registered test of two shape corrections to the possession simulation.

Written and committed before any result was seen (2026-09-30), after the second
Guardians handoff.

The simulation's mean is anchored to the game model. These correct its shape:

    scale    one factor for margins and one for totals, narrowing the simulated
             spread to the spread held-out results actually have. Drives drawn
             from a league-wide table carry the differences between games as
             well as the variation within one, so 22 of them compounded
             overstate a single game (the handoff's pooling trap).
    keys     one weight per absolute margin, lifting the simulation's share of
             3s and 7s to the share football really produces. Our simulation
             lands on exactly 3 about 10% of the time; the real figure is 15%.

Both constants are measured on 2012-2015 and never on the window they are
graded against, and the in-window optimum is reported beside each so the gap
is on the record. Every correction re-centres on the projection, so none of
them moves the mean.

Variants: production (recentred, as adopted on 2026-09-21), +scale, +keys,
+both. Markets, pushes set aside: cover at the closing spread, over at the
closing total, and the moneyline, which today is priced by the key-number
margin distribution rather than the simulation.

Tuning window 2012-2015: the lowest log loss per market picks that market's
variant; if production wins, that market stops there. Confirmation 2016-2025,
run once, adopt only at paired z >= 2. Nothing else is tried afterwards.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from browns_report.config import load_settings
from browns_report.ingest.corpus import Corpus
from browns_report.projections import backtest, distribution, drives, history, model
from browns_report.projections import simulation as sim

MEASURE = tuple(range(2012, 2016))      # constants, and the variant choice
CONFIRM = tuple(range(2016, 2026))      # graded once
SMOOTHING = 25.0                        # pseudo-games behind each key-number weight
Z_ADOPT = 2.0
VARIANTS = ("production", "scale", "keys", "both")


def log_loss(p, y):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def held_out_games(settings):
    corpus = Corpus(settings.data_dir / "corpus")
    cache = settings.data_dir / "derived"
    past = history.load(corpus, as_of=datetime(2026, 2, 20, tzinfo=timezone.utc),
                        cache_dir=cache, last_season=2025)
    _, held = backtest.run(past.games, model.features(past.games, past.passers), last_test=2025)
    drive_rows = drives.cached_drives(corpus, list(range(history.FIRST_PBP_SEASON, 2026)), cache)
    return past.games, held, drive_rows


def simulate_season(tables, rows):
    """Every game's raw simulated margins and totals, keyed by game id."""
    out = {}
    for row in rows.itertuples(index=False):
        home = (row.projected_total + row.projected_margin) / 2
        away = (row.projected_total - row.projected_margin) / 2
        game = sim.simulate(tables, home, away, game_id=row.game_id)
        out[row.game_id] = (game.margin, game.total)
    return out


def measure_scales(raw, rows):
    """How much narrower held-out results are than the simulation says."""
    sim_margin, sim_total, margin_error, total_error = [], [], [], []
    for row in rows.itertuples(index=False):
        margins, totals = raw[row.game_id]
        sim_margin.append(margins.var())
        sim_total.append(totals.var())
        margin_error.append(row.result - row.projected_margin)
        total_error.append(row.total - row.projected_total)
    return (float(np.sqrt(np.var(margin_error) / np.mean(sim_margin))),
            float(np.sqrt(np.var(total_error) / np.mean(sim_total))))


def measure_weights(raw, rows, scale):
    """Per absolute margin, how much more often football lands there than the
    simulation does."""
    size = sim.MAX_SHAPED_MARGIN + 1
    simulated = np.zeros(size)
    for row in rows.itertuples(index=False):
        margins, _ = raw[row.game_id]
        shaped, share = sim.reshape(margins, row.projected_margin, scale, None)
        index = np.minimum(np.abs(shaped).astype(int), size - 1)
        np.add.at(simulated, index, share)
    observed = np.zeros(size)
    index = np.minimum(np.abs(rows["result"].to_numpy()).astype(int), size - 1)
    np.add.at(observed, index, 1.0)
    share_observed = (observed + SMOOTHING / size) / (observed.sum() + SMOOTHING)
    share_simulated = (simulated + SMOOTHING / size) / (simulated.sum() + SMOOTHING)
    return share_observed / share_simulated


def price(raw, rows, shapes):
    """Each variant's prices per game, from the one production pricing path."""
    out = []
    for row in rows.itertuples(index=False):
        margins, totals = raw[row.game_id]
        record = {"game_id": row.game_id, "season": row.season}
        for name, shape in shapes.items():
            margin, weight = sim.reshape(margins, row.projected_margin, shape.margin_scale,
                                         shape.margin_weights)
            total, total_weight = sim.reshape(totals, row.projected_total, shape.total_scale, None)
            if np.isfinite(row.spread_line):
                covers = float(weight @ (margin > row.spread_line))
                push = float(weight @ (margin == row.spread_line))
                record[f"{name}_cover"] = covers / max(1 - push, 1e-9)
            if np.isfinite(row.total_line):
                over = float(total_weight @ (total > row.total_line))
                push = float(total_weight @ (total == row.total_line))
                record[f"{name}_over"] = over / max(1 - push, 1e-9)
            record[f"{name}_win"] = (float(weight @ (margin > 0))
                                     + 0.5 * float(weight @ (margin == 0)))
        out.append(record)
    return pd.DataFrame(out)


def current_layer(held):
    """What the margin distribution and the normal price today, per season,
    fitted on earlier seasons' held-out residuals only."""
    held = held.copy()
    scored = np.isfinite(held["projected_margin"]) & held["result"].notna()
    season = held["season"].to_numpy()
    for column in ("layer_cover", "layer_over", "layer_win"):
        held[column] = np.nan
    for year in sorted(set(season[scored])):
        past, target = scored & (season < year), scored & (season == year)
        if len(set(season[past])) < backtest.MIN_PROBABILITY_HISTORY:
            continue
        sd = float(np.std(held.loc[past, "result"] - held.loc[past, "projected_margin"]))
        weighting = past & (season >= backtest.FIRST_WEIGHT_SEASON)
        weights = (distribution.fit_weights(held.loc[weighting, "projected_margin"].to_numpy(),
                                            held.loc[weighting, "result"].to_numpy(), sd)
                   if weighting.sum() >= 250 else np.ones(distribution.MAX_MARGIN + 1))
        margins = distribution.MarginDistribution(sd=sd, weights=weights)
        mu = held.loc[target, "projected_margin"].to_numpy()
        covers, pushes = margins.cover(mu, held.loc[target, "spread_line"].to_numpy())
        held.loc[target, "layer_cover"] = covers / np.clip(1 - pushes, 1e-9, None)
        held.loc[target, "layer_win"] = margins.win_probability(mu)
        total_sd = float(np.std(held.loc[past, "total"] - held.loc[past, "projected_total"]))
        total_mu = held.loc[target, "projected_total"].to_numpy()
        line = held.loc[target, "total_line"].to_numpy()
        over = 1 - norm.cdf(np.floor(line) + 0.5, total_mu, total_sd)
        whole = line == np.floor(line)
        push = np.where(whole, norm.cdf(line + 0.5, total_mu, total_sd)
                        - norm.cdf(line - 0.5, total_mu, total_sd), 0.0)
        held.loc[target, "layer_over"] = over / np.clip(1 - push, 1e-9, None)
    return held


def main(out_path: Path) -> None:
    settings = load_settings()
    games, held, drive_rows = held_out_games(settings)
    held = current_layer(held)
    rows = held[np.isfinite(held["projected_margin"]) & held["result"].notna()
                & held["season"].isin(MEASURE + CONFIRM)].copy()

    raw = {}
    for year in sorted(set(rows["season"])):
        tables = sim.Tables.fit(sim.table_window(drive_rows, year))
        raw.update(simulate_season(tables, rows[rows["season"] == year]))

    measured = rows[rows["season"].isin(MEASURE)]
    margin_scale, total_scale = measure_scales(raw, measured)
    weights = measure_weights(raw, measured, margin_scale)
    report = {"measured_on": list(MEASURE), "margin_scale": margin_scale,
              "total_scale": total_scale,
              "weight_at_3": float(weights[3]), "weight_at_7": float(weights[7]),
              "weight_at_0": float(weights[0])}
    print(f"measured on {MEASURE[0]}-{MEASURE[-1]}: margin scale {margin_scale:.3f}, "
          f"total scale {total_scale:.3f}, weight at 3 {weights[3]:.2f}, at 7 {weights[7]:.2f}")

    # The in-window optimum, for the record: the scale the graded window would
    # have chosen if the constant had been fitted there.
    inside = rows[rows["season"].isin(CONFIRM)]
    report["in_window_optimum"] = dict(zip(("margin_scale", "total_scale"),
                                           measure_scales(raw, inside)))
    print("in-window optimum (not used):", {k: round(v, 3) for k, v
                                            in report["in_window_optimum"].items()})

    shapes = {
        "production": sim.Shape(),
        "scale": sim.Shape(margin_scale=margin_scale, total_scale=total_scale),
        "keys": sim.Shape(margin_weights=weights),
        "both": sim.Shape(margin_scale=margin_scale, total_scale=total_scale,
                          margin_weights=weights),
    }
    priced = price(raw, rows, shapes).merge(
        rows[["game_id", "season", "result", "total", "spread_line", "total_line",
              "layer_cover", "layer_over", "layer_win"]], on=["game_id", "season"])

    markets = {
        "cover": (priced["result"] != priced["spread_line"],
                  (priced["result"] > priced["spread_line"]).astype(float), "cover"),
        "over": (priced["total"] != priced["total_line"],
                 (priced["total"] > priced["total_line"]).astype(float), "over"),
        "moneyline": (pd.Series(True, index=priced.index),
                      np.where(priced["result"] > 0, 1.0, np.where(priced["result"] < 0, 0.0, 0.5)),
                      "win"),
    }
    report["markets"] = {}
    for market, (decided, y, suffix) in markets.items():
        frame = priced[decided & priced[f"production_{suffix}"].notna()]
        truth = np.asarray(y)[decided.to_numpy() & priced[f"production_{suffix}"].notna().to_numpy()]
        tune = frame["season"].isin(MEASURE).to_numpy()
        scores = {v: log_loss(frame[f"{v}_{suffix}"], truth)[tune].mean() for v in VARIANTS}
        # The moneyline is priced today by the margin distribution, not the simulation.
        baseline_column = "layer_win" if market == "moneyline" else f"production_{suffix}"
        base_tune = log_loss(frame[baseline_column], truth)[tune].mean()
        print(f"tuning  {market:9s} current {base_tune:.4f}  "
              + "  ".join(f"{v} {s:.4f}" for v, s in scores.items()))
        best = min(scores, key=scores.get)
        entry = {"tuning_current": base_tune, "tuning": scores, "variant": best}
        if scores[best] >= base_tune:
            entry["decision"] = "what we price with today won the tuning window; not confirmed"
            print(f"confirm {market}: current pricing won the tuning window; not run")
        else:
            confirm = frame["season"].isin(CONFIRM).to_numpy()
            new = log_loss(frame[f"{best}_{suffix}"], truth)[confirm]
            old = log_loss(frame[baseline_column], truth)[confirm]
            d = new - old
            se = float(d.std(ddof=1) / np.sqrt(len(d)))
            z = -float(d.mean()) / se
            entry.update(current=float(old.mean()), candidate=float(new.mean()),
                         change=float(d.mean()), se=se, z=z, games=int(confirm.sum()),
                         adopt=bool(z >= Z_ADOPT))
            print(f"confirm {market}: {best} {old.mean():.4f} -> {new.mean():.4f} "
                  f"(change {d.mean():+.5f}, se {se:.5f}, z {z:.2f}, {confirm.sum()} games) -> "
                  f"{'ADOPT' if z >= Z_ADOPT else 'do not adopt'}")
        report["markets"][market] = entry

    # How often each variant lands on the key numbers, against the truth.
    confirm = priced["season"].isin(CONFIRM)
    report["key_numbers"] = {
        "observed_3": float((priced.loc[confirm, "result"].abs() == 3).mean()),
        "observed_7": float((priced.loc[confirm, "result"].abs() == 7).mean())}
    print("observed |margin| = 3:", round(report["key_numbers"]["observed_3"], 4),
          "| = 7:", round(report["key_numbers"]["observed_7"], 4))
    out_path.write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("simulation_shape_result.json"))
