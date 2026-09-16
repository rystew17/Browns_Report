"""Project one game, in the terms the insight engine reads.

This is the only module that knows both halves: the fitted engines in
`projections` and the `insight.projection.ProjectedGame` contract the notes are
written against. Everything upstream is a walk or a fit; everything downstream
is prose.

The spread and total models are fitted on every game final before the target
kicks off. The probabilities are not fitted on those same games: the residual
spread and the key-number weights come from the backtest's *held-out*
projections, because in-sample residuals are narrower than the truth and would
make every probability overconfident.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from browns_report.insight import projection as contract
from browns_report.projections import backtest as backtest_mod
from browns_report.projections import distribution as dist_mod
from browns_report.projections import model as model_mod

# The central share of outcomes the stated margin range covers.
INTERVAL = 0.80
# Bands for reading how model-market disagreements have resolved.
DISAGREEMENT_EDGES = (0.0, 1.0, 2.0, 3.0, 4.5, 6.0)


def disagreement_record(held_out: pd.DataFrame, gap: float) -> contract.Disagreement | None:
    """How held-out disagreements the size of `gap` resolved."""
    scored = held_out[np.isfinite(held_out["projected_margin"]) & held_out["spread_line"].notna()]
    size = abs(gap)
    edges = list(DISAGREEMENT_EDGES) + [None]
    for low, high in zip(edges[:-1], edges[1:]):
        if size >= low and (high is None or size < high):
            break
    band_gap = (scored["projected_margin"] - scored["spread_line"]).abs()
    band = scored[(band_gap >= low) & ((band_gap < high) if high is not None else True)]
    decided = band[band["result"] != band["spread_line"]]
    if len(decided) < 30:
        return None
    side = (np.sign(decided["result"] - decided["spread_line"])
            == np.sign(decided["projected_margin"] - decided["spread_line"]))
    return contract.Disagreement(
        low=float(low), high=None if high is None else float(high), games=int(len(decided)),
        model_side_rate=float(side.mean()),
        model_error=float((band["result"] - band["projected_margin"]).abs().mean()),
        market_error=float((band["result"] - band["spread_line"]).abs().mean()))


@dataclass
class Projection:
    """The contract plus the working a reader or a test may want to inspect."""

    game: contract.ProjectedGame
    backtest: backtest_mod.BacktestResult
    spread_coefficients: dict[str, float]
    total_coefficients: dict[str, float]
    home_starter: str | None
    away_starter: str | None
    home_qb_rating: float
    away_qb_rating: float


def _interval(margins: dist_mod.MarginDistribution, mu: float, share: float) -> tuple[float, float]:
    pmf = margins.pmf(mu)[0]
    cdf = np.cumsum(pmf)
    tail = (1 - share) / 2
    low = dist_mod.MARGINS[int(np.searchsorted(cdf, tail))]
    high = dist_mod.MARGINS[int(np.searchsorted(cdf, 1 - tail))]
    return float(low), float(high)


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def project(games: pd.DataFrame, passers: pd.DataFrame, game_id: str, *,
            params: model_mod.Params = model_mod.Params()) -> Projection:
    matches = np.flatnonzero(games["game_id"].to_numpy() == game_id)
    if not len(matches):
        raise KeyError(f"{game_id} is not in the game history")
    index = int(matches[0])
    row = games.iloc[index]

    frame = model_mod.features(games, passers, params)
    rows = model_mod.training_rows(games, before_index=index)
    spread = model_mod.fit_spread(frame, games, rows)
    total = model_mod.fit_total(frame, games, rows)
    x_spread = frame.loc[index, list(model_mod.SPREAD_FEATURES)].to_numpy(dtype=float)
    x_total = frame.loc[index, list(model_mod.TOTAL_FEATURES)].to_numpy(dtype=float)
    margin = float(spread.predict(x_spread)[0])
    projected_total = float(total.predict(x_total)[0])

    # Held-out record and the probability layer, from seasons before this one.
    target_season = int(row["season"])
    summary, held_out = backtest_mod.run(games.iloc[:index].reset_index(drop=True),
                                         frame.iloc[:index].reset_index(drop=True),
                                         last_test=target_season - 1)
    scored = held_out[np.isfinite(held_out["projected_margin"])]
    residual_sd = float(np.std(scored["result"] - scored["projected_margin"]))
    weighting = scored[scored["season"] >= backtest_mod.FIRST_WEIGHT_SEASON]
    weights = dist_mod.fit_weights(weighting["projected_margin"].to_numpy(),
                                   weighting["result"].to_numpy(), residual_sd)
    margins = dist_mod.MarginDistribution(sd=residual_sd, weights=weights)

    contributions = spread.contributions(x_spread)
    drivers = tuple(contract.Driver(label=model_mod.SPREAD_LABELS[name], points=points)
                    for name, points in contributions.items())

    game = contract.ProjectedGame(
        home=str(row["home_team"]), away=str(row["away_team"]),
        margin=margin,
        win_probability=float(margins.win_probability(margin)[0]),
        total=projected_total,
        margin_interval=_interval(margins, margin, INTERVAL),
        market_margin=_finite(row.get("spread_line")),
        market_total=_finite(row.get("total_line")),
        key_numbers={n: p for n, p in margins.key_numbers(margin).items()},
        drivers=drivers,
        disagreement=(disagreement_record(held_out, margin - float(row["spread_line"]))
                      if _finite(row.get("spread_line")) is not None else None),
        backtest=contract.Backtest(
            seasons=(summary.first_season, summary.last_season),
            games=summary.games,
            margin_error=summary.spread_error,
            market_margin_error=summary.market_spread_error,
            log_loss=summary.win_log_loss,
            baseline_log_loss=summary.coin_log_loss,
        ),
    )
    return Projection(
        game=game, backtest=summary,
        spread_coefficients=spread.raw_coefficients(),
        total_coefficients=total.raw_coefficients(),
        home_starter=frame.loc[index, "home_starter"],
        away_starter=frame.loc[index, "away_starter"],
        home_qb_rating=float(frame.loc[index, "home_qb_rating"]),
        away_qb_rating=float(frame.loc[index, "away_qb_rating"]),
    )
