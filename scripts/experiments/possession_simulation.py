"""Pre-registered test of the possession simulation (`projections.simulation`)
for totals, spreads and player props.

Written and committed before any result was seen (2026-09-21).

A. PRICES -- totals and spreads
   Each held-out game is simulated 4,000 times, anchored to the current game
   model's held-out projection, with drive tables fitted on the five seasons
   before it (fewer before 2014). Graded markets, pushes set aside:
       over     P(total > closing total)
       cover    P(home margin > closing spread)
   The bar is the current probability layer, rebuilt exactly as the backtest
   builds it: a normal for totals, the key-number margin distribution for
   spreads, each fitted on earlier seasons' held-out residuals.

   Three simulation variants:
       raw        the simulated scores as they come
       recentred  shifted, by a whole number of points, so the simulated
                  mean total and margin sit on the game model's projection
       rescaled   recentred, then deviations scaled to the spread of the
                  earlier seasons' held-out residuals and rounded to whole points

   Tuning window 2014-2015 (the first seasons the current layer can be scored):
   the variant with the lowest log loss is chosen per market. If the current
   layer beats all three on a market, that market stops there.
   Confirmation window 2016-2025, run once. Adopt a market only if its log
   loss falls with z >= 2, paired per game.

B. PROPS -- game script in the player model
   Each game's simulation gives each team's expected dropbacks and runs under
   the script that matchup tends to produce, relative to the league mean.
   One variant: `script_x` = the player's level x that ratio (dropbacks for
   passing, receiving and receptions; runs for rushing) joins each market's
   features. Graded on 2016-2025, each season fitted on earlier ones, on the
   same rows for both models: mean pinball loss over the five quantiles
   (jittered counts for receptions, as the backtest scores them), with
   standard errors clustered by game. Adopt a market only if pinball loss
   falls with z >= 2 and the median's absolute error does not rise with z >= 1.

Nothing else is tried after the confirmation is seen.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from browns_report.config import load_settings
from browns_report.ingest.corpus import Corpus
from browns_report.projections import backtest, distribution, drives, history, model
from browns_report.projections import players as P
from browns_report.projections import simulation as sim

TUNING = (2014, 2015)
CONFIRMATION = tuple(range(2016, 2026))
VARIANTS = ("raw", "recentred", "rescaled")
Z_ADOPT = 2.0
Z_HARM = 1.0
QUANTILES = np.array(P.QUANTILES)


def log_loss(p, y):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def current_layer(held: pd.DataFrame) -> pd.DataFrame:
    """The backtest's probability layer, per game: P(over) and P(cover), pushes set aside."""
    held = held.copy()
    scored = np.isfinite(held["projected_margin"]) & held["result"].notna()
    season = held["season"].to_numpy()
    held["base_over"] = np.nan
    held["base_cover"] = np.nan
    held["margin_sd"] = np.nan
    held["total_sd"] = np.nan
    for year in sorted(set(season[scored])):
        past = scored & (season < year)
        target = scored & (season == year)
        if len(set(season[past])) < backtest.MIN_PROBABILITY_HISTORY:
            continue
        resid = held.loc[past, "result"] - held.loc[past, "projected_margin"]
        sd = float(np.std(resid))
        weighting = past & (season >= backtest.FIRST_WEIGHT_SEASON)
        weights = (distribution.fit_weights(held.loc[weighting, "projected_margin"].to_numpy(),
                                            held.loc[weighting, "result"].to_numpy(), sd)
                   if weighting.sum() >= 250 else np.ones(distribution.MAX_MARGIN + 1))
        margins = distribution.MarginDistribution(sd=sd, weights=weights)
        covers, pushes = margins.cover(held.loc[target, "projected_margin"].to_numpy(),
                                       held.loc[target, "spread_line"].to_numpy())
        held.loc[target, "base_cover"] = covers / np.clip(1 - pushes, 1e-9, None)
        total_sd = float(np.std(held.loc[past, "total"] - held.loc[past, "projected_total"]))
        mu = held.loc[target, "projected_total"].to_numpy()
        line = held.loc[target, "total_line"].to_numpy()
        over = 1 - norm.cdf(np.floor(line) + 0.5, mu, total_sd)
        whole = line == np.floor(line)
        push = np.where(whole, norm.cdf(line + 0.5, mu, total_sd) - norm.cdf(line - 0.5, mu, total_sd), 0.0)
        held.loc[target, "base_over"] = over / np.clip(1 - push, 1e-9, None)
        held.loc[target, "margin_sd"] = sd
        held.loc[target, "total_sd"] = total_sd
    return held


def conditional(values: np.ndarray, line: float) -> float:
    push = np.mean(values == line)
    return float(np.mean(values > line) / (1 - push)) if push < 1 else 0.5


def simulate_all(games, held, drive_rows, seasons):
    """Per game: the simulation's prices under each variant, and team volume."""
    tables = {}
    out = []
    by_id = games.set_index("game_id")
    for row in held.itertuples(index=False):
        if row.season not in seasons or not np.isfinite(row.projected_margin):
            continue
        if row.season not in tables:
            window = drive_rows[(drive_rows["season"] < row.season)
                                & (drive_rows["season"] >= row.season - sim.TABLE_SEASONS)]
            tables[row.season] = sim.Tables.fit(window)
        home = (row.projected_total + row.projected_margin) / 2
        away = (row.projected_total - row.projected_margin) / 2
        game = sim.simulate(tables[row.season], home, away, game_id=row.game_id)
        total, margin = game.total, game.margin
        shift_t = round(row.projected_total - total.mean())
        shift_m = round(row.projected_margin - margin.mean())
        record = {"game_id": row.game_id, "season": row.season,
                  "home_team": row.home_team, "away_team": row.away_team,
                  "home_dropbacks": game.home_dropbacks, "away_dropbacks": game.away_dropbacks,
                  "home_rushes": game.home_rushes, "away_rushes": game.away_rushes}
        if np.isfinite(row.total_line) and np.isfinite(row.spread_line):
            record["raw_over"] = conditional(total, row.total_line)
            record["raw_cover"] = conditional(margin, row.spread_line)
            record["recentred_over"] = conditional(total + shift_t, row.total_line)
            record["recentred_cover"] = conditional(margin + shift_m, row.spread_line)
            if np.isfinite(getattr(row, "total_sd", np.nan)):
                t_dev = (total + shift_t) - row.projected_total
                m_dev = (margin + shift_m) - row.projected_margin
                t_scaled = np.round(row.projected_total + t_dev * row.total_sd / t_dev.std())
                m_scaled = np.round(row.projected_margin + m_dev * row.margin_sd / m_dev.std())
                record["rescaled_over"] = conditional(t_scaled, row.total_line)
                record["rescaled_cover"] = conditional(m_scaled, row.spread_line)
        out.append(record)
    return pd.DataFrame(out)


def price_test(held, sims, report):
    frame = held.merge(sims, on=["game_id", "season", "home_team", "away_team"], how="inner")
    frame = frame[frame["base_over"].notna() & frame["base_cover"].notna()]
    results = {}
    for market, line, actual in (("over", "total_line", "total"), ("cover", "spread_line", "result")):
        decided = frame[frame[actual] != frame[line]]
        y = (decided[actual] > decided[line]).astype(float).to_numpy()
        tune = decided["season"].isin(TUNING).to_numpy()
        base_tune = log_loss(decided[f"base_{market}"], y)[tune].mean()
        scores = {v: log_loss(decided[f"{v}_{market}"], y)[tune].mean() for v in VARIANTS}
        print(f"tuning  {market:5s} current {base_tune:.4f}  "
              + "  ".join(f"{v} {s:.4f}" for v, s in scores.items()) + f"  ({tune.sum()} games)")
        best = min(scores, key=scores.get)
        entry = {"tuning_current": base_tune, "tuning": scores}
        if scores[best] >= base_tune:
            entry["decision"] = "current layer won the tuning window; not confirmed"
            print(f"confirm {market}: current layer won the tuning window; not run")
        else:
            confirm = decided["season"].isin(CONFIRMATION).to_numpy()
            d = log_loss(decided[f"{best}_{market}"], y)[confirm] - log_loss(decided[f"base_{market}"], y)[confirm]
            se = d.std(ddof=1) / np.sqrt(len(d))
            z = -d.mean() / se
            entry.update(variant=best, change=d.mean(), se=se, z=z, games=int(confirm.sum()),
                         current=log_loss(decided[f"base_{market}"], y)[confirm].mean(),
                         adopt=bool(z >= Z_ADOPT))
            print(f"confirm {market}: {best} change {d.mean():+.5f} (se {se:.5f}, z {z:.2f}) "
                  f"over {confirm.sum()} games -> {'ADOPT' if z >= Z_ADOPT else 'do not adopt'}")
        results[market] = entry
    report["prices"] = results


def pinball(quantiles, y):
    diff = y[:, None] - quantiles
    return np.mean(np.maximum(QUANTILES * diff, (QUANTILES - 1) * diff), axis=1)


def clustered_se(values, clusters):
    frame = pd.DataFrame({"v": values - values.mean(), "c": clusters})
    sums = frame.groupby("c")["v"].sum().to_numpy()
    return float(np.sqrt((sums ** 2).sum()) / len(values))


def props_test(corpus, cache, games, held, sims, report):
    finished = set(games.loc[games["finished"], "game_id"])
    rows = P.load_rows(corpus, finished_ids=finished, last_season=2025, cache_dir=cache)
    context = held[["game_id", "home_team", "projected_margin", "projected_total"]]
    frame = P.feature_frame(rows, context)
    history_rows = frame[~frame["target"]]

    volume = []
    for side in ("home", "away"):
        part = sims[["game_id", "season", f"{side}_team", f"{side}_dropbacks", f"{side}_rushes"]]
        volume.append(part.set_axis(["game_id", "season", "team", "dropbacks", "rushes"], axis=1))
    volume = pd.concat(volume)
    for column in ("dropbacks", "rushes"):
        volume[f"{column}_ratio"] = volume[column] / volume.groupby("season")[column].transform("mean")
    script = history_rows[["game_id", "team"]].merge(volume, on=["game_id", "team"], how="left")
    script.index = history_rows.index

    results = {}
    for market in P.MARKETS:
        features = P.market_features(history_rows, market)
        ratio = script["rushes_ratio"] if market.stat == "rushing_yards" else script["dropbacks_ratio"]
        features["script_x"] = features["long"] * ratio
        extended = replace(market, features=market.features + ("script_x",))
        rows_ok = (P.eligible(history_rows, market.positions, market.min_share)
                   & P._usable(features, extended.features))
        base_loss, new_loss, base_err, new_err, clusters = [], [], [], [], []
        for season in CONFIRMATION:
            train = rows_ok & history_rows["season"].lt(season)
            test = rows_ok & history_rows["season"].eq(season)
            if train.sum() < 500 or not test.any():
                continue
            y = history_rows.loc[test, market.stat].to_numpy(dtype=float)
            scored = y + P.jitter(len(y)) if market.discrete else y
            for variant, losses, errors in ((market, base_loss, base_err),
                                            (extended, new_loss, new_err)):
                fitted = P.fit_market(features[train], history_rows.loc[train, market.stat], variant)
                q = fitted.predict(P._design(features[test], variant.features))
                losses.append(pinball(q, scored))
                median = q[:, list(P.QUANTILES).index(0.5)]
                if market.discrete:
                    median = P.count_quantile(median)
                errors.append(np.abs(y - median))
            clusters.append(history_rows.loc[test, "game_id"].to_numpy())
        b, n = np.concatenate(base_loss), np.concatenate(new_loss)
        be, ne = np.concatenate(base_err), np.concatenate(new_err)
        c = np.concatenate(clusters)
        d, de = n - b, ne - be
        se, se_e = clustered_se(d, c), clustered_se(de, c)
        z, z_harm = -d.mean() / se, de.mean() / se_e
        adopt = bool(z >= Z_ADOPT and z_harm < Z_HARM)
        results[market.key] = {"rows": len(d), "pinball_current": b.mean(), "pinball_script": n.mean(),
                               "change": d.mean(), "se": se, "z": z,
                               "median_error_change": de.mean(), "median_error_z": z_harm,
                               "adopt": adopt}
        print(f"props   {market.key:16s} pinball {b.mean():.4f} -> {n.mean():.4f} "
              f"(change {d.mean():+.5f}, se {se:.5f}, z {z:.2f}); median error "
              f"{de.mean():+.4f} (z {z_harm:.2f}) over {len(d)} rows -> "
              f"{'ADOPT' if adopt else 'do not adopt'}")
    report["props"] = results


def main(out_path: Path) -> None:
    settings = load_settings()
    corpus = Corpus(settings.data_dir / "corpus")
    cache = settings.data_dir / "derived"
    past = history.load(corpus, as_of=datetime(2026, 2, 20, tzinfo=timezone.utc),
                        cache_dir=cache, last_season=2025)
    games = past.games
    _, held = backtest.run(games, model.features(games, past.passers), last_test=2025)
    held = current_layer(held)
    drive_rows = drives.cached_drives(corpus, list(range(history.FIRST_PBP_SEASON, 2026)), cache)
    sims = simulate_all(games, held, drive_rows, set(range(2012, 2026)))
    report: dict = {}
    price_test(held, sims, report)
    props_test(corpus, cache, games, held, sims, report)
    out_path.write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("possession_simulation_result.json"))
