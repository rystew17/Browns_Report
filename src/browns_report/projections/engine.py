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

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from browns_report.insight import projection as contract
from browns_report.projections import backtest as backtest_mod
from browns_report.projections import distribution as dist_mod
from browns_report.projections import model as model_mod
from browns_report.projections import simulation as sim_mod

# The central share of outcomes the stated margin range covers.
INTERVAL = 0.80
# Bands for reading how model-market disagreements have resolved.
DISAGREEMENT_EDGES = (0.0, 1.0, 2.0, 3.0, 4.5, 6.0)


def disagreement_table(held_out: pd.DataFrame) -> tuple[contract.Disagreement, ...]:
    """The record for every band, smallest disagreement first."""
    edges = list(DISAGREEMENT_EDGES) + [None]
    records = []
    for low, high in zip(edges[:-1], edges[1:]):
        midpoint = low + 0.01
        record = disagreement_record(held_out, midpoint)
        if record is not None:
            records.append(record)
    return tuple(records)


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
    home_starter_name: str | None
    away_starter_name: str | None
    home_qb_rating: float
    away_qb_rating: float
    # Against the market's own numbers, so a reader can set one beside the other.
    market_win_probability: float | None = None
    cover_probability: float | None = None      # home covers the market line
    push_probability: float | None = None
    over_probability: float | None = None       # over the market total
    total_push_probability: float | None = None
    # "simulation" when the possession simulation priced cover and over (the
    # adopted method), "distribution" when no drive history was supplied.
    priced_by: str = "distribution"
    total_interval: tuple[float, float] | None = None
    disagreement_table: tuple[contract.Disagreement, ...] = ()
    # Every earlier game's held-out projection: the player model reads its
    # implied team points and margin as context, never the market's.
    held_out: pd.DataFrame | None = field(default=None, repr=False)
    # The feature frame the fit read, so the week's other games can be
    # projected from the same fit without walking history again.
    frame: pd.DataFrame | None = field(default=None, repr=False)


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


@dataclass
class Fit:
    """What every game of one slate shares: one feature walk, one backtest.

    The expensive half of a projection does not depend on which game is being
    projected. `features` walks twenty-seven seasons, and the backtest refits
    the model once per held-out season; between them they are nearly all of a
    build. Both read only games before the target season, so a whole week
    takes them once and `project_one` then costs milliseconds a game plus its
    simulation.

    `before_index` is the row the shared backtest was cut at. Any later game of
    the same season reads the same held-out record, because the backtest tests
    seasons up to `season - 1` and trains on finished games before each of
    them: the rows between the two indices are all in the target season, which
    neither step can see. `project_one` refits the spread and total models at
    each game's own index anyway, so a projection taken from a slate is the one
    projecting that game alone gives, to the last bit.
    """

    games: pd.DataFrame
    passers: pd.DataFrame
    frame: pd.DataFrame
    season: int
    before_index: int
    summary: backtest_mod.BacktestResult
    held_out: pd.DataFrame = field(repr=False)
    margins: dist_mod.MarginDistribution = field(repr=False)
    disagreement: tuple[contract.Disagreement, ...] = ()
    # Possession-simulation tables for this season, fitted from the five
    # seasons before it. None when no drive history was supplied.
    tables: sim_mod.Tables | None = None


def _index_of(games: pd.DataFrame, game_id: str) -> int:
    matches = np.flatnonzero(games["game_id"].to_numpy() == game_id)
    if not len(matches):
        raise KeyError(f"{game_id} is not in the game history")
    return int(matches[0])


def fit(games: pd.DataFrame, passers: pd.DataFrame, *, season: int, before_index: int,
        params: model_mod.Params = model_mod.Params(),
        drive_rows: pd.DataFrame | None = None) -> Fit:
    """The shared half of a projection: features, the backtest, the margin
    distribution and the simulation tables."""
    frame = model_mod.features(games, passers, params)

    # Held-out record and the probability layer, from seasons before this one.
    summary, held_out = backtest_mod.run(games.iloc[:before_index].reset_index(drop=True),
                                         frame.iloc[:before_index].reset_index(drop=True),
                                         last_test=season - 1)
    scored = held_out[np.isfinite(held_out["projected_margin"])]
    residual_sd = float(np.std(scored["result"] - scored["projected_margin"]))
    weighting = scored[scored["season"] >= backtest_mod.FIRST_WEIGHT_SEASON]
    weights = dist_mod.fit_weights(weighting["projected_margin"].to_numpy(),
                                   weighting["result"].to_numpy(), residual_sd)
    margins = dist_mod.MarginDistribution(sd=residual_sd, weights=weights)

    window = (sim_mod.table_window(drive_rows, season)
              if drive_rows is not None else None)
    tables = (sim_mod.Tables.fit(window)
              if window is not None and not window.empty else None)

    return Fit(games=games, passers=passers, frame=frame, season=season,
               before_index=before_index, summary=summary, held_out=held_out,
               margins=margins, disagreement=disagreement_table(held_out),
               tables=tables)


def project(games: pd.DataFrame, passers: pd.DataFrame, game_id: str, *,
            params: model_mod.Params = model_mod.Params(),
            drive_rows: pd.DataFrame | None = None) -> Projection:
    """One game, fitted and projected on its own."""
    index = _index_of(games, game_id)
    fitted = fit(games, passers, season=int(games.iloc[index]["season"]),
                 before_index=index, params=params, drive_rows=drive_rows)
    return project_one(fitted, game_id)


def project_one(fitted: Fit, game_id: str) -> Projection:
    """One game of a slate, from a fit the whole slate shares."""
    games, frame = fitted.games, fitted.frame
    index = _index_of(games, game_id)
    row = games.iloc[index]

    rows = model_mod.training_rows(games, before_index=index)
    spread = model_mod.fit_spread(frame, games, rows)
    total = model_mod.fit_total(frame, games, rows)
    x_spread = frame.loc[index, list(model_mod.SPREAD_FEATURES)].to_numpy(dtype=float)
    x_total = frame.loc[index, list(model_mod.TOTAL_FEATURES)].to_numpy(dtype=float)
    margin = float(spread.predict(x_spread)[0])
    projected_total = float(total.predict(x_total)[0])

    summary, held_out = fitted.summary, fitted.held_out
    margins = fitted.margins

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
    line = _finite(row.get("spread_line"))
    total_line = _finite(row.get("total_line"))
    cover = push = over = None
    if line is not None:
        covers, pushes = margins.cover(margin, line)
        cover, push = float(covers[0]), float(pushes[0])
    totals = dist_mod.TotalDistribution(sd=summary.total_residual_sd)
    if total_line is not None:
        over = float(totals.over(projected_total, total_line)[0])
    total_push = None
    priced_by = "distribution"
    if fitted.tables is not None and (line is not None or total_line is not None):
        prices = sim_mod.closing_prices(
            fitted.tables, game_id=game_id, projected_margin=margin,
            projected_total=projected_total, spread_line=line, total_line=total_line)
        cover, push = prices.cover, prices.push
        over, total_push = prices.over, prices.total_push
        priced_by = "simulation"
    home_ml, away_ml = _finite(row.get("home_moneyline")), _finite(row.get("away_moneyline"))
    market_win = (float(backtest_mod._no_vig(np.array([home_ml]), np.array([away_ml]))[0])
                  if home_ml is not None and away_ml is not None else None)
    spread_of_total = summary.total_residual_sd * TOTAL_INTERVAL_Z

    return Projection(
        game=game, backtest=summary,
        spread_coefficients=spread.raw_coefficients(),
        total_coefficients=total.raw_coefficients(),
        home_starter=frame.loc[index, "home_starter"],
        away_starter=frame.loc[index, "away_starter"],
        home_starter_name=_starter_name(games, fitted.passers, index, "home",
                                        frame.loc[index, "home_starter"]),
        away_starter_name=_starter_name(games, fitted.passers, index, "away",
                                        frame.loc[index, "away_starter"]),
        home_qb_rating=float(frame.loc[index, "home_qb_rating"]),
        away_qb_rating=float(frame.loc[index, "away_qb_rating"]),
        market_win_probability=market_win,
        cover_probability=cover, push_probability=push, over_probability=over,
        total_push_probability=total_push, priced_by=priced_by,
        total_interval=(projected_total - spread_of_total, projected_total + spread_of_total),
        disagreement_table=fitted.disagreement,
        held_out=held_out,
        frame=frame,
    )


# z for the central 80% of a normal, for the stated range of totals.
TOTAL_INTERVAL_Z = 1.2816


def _starter_name(games: pd.DataFrame, passers: pd.DataFrame, index: int, side: str,
                  starter_id) -> str | None:
    """A starter's name as the schedule gives it, or as play-by-play last knew him.

    Starters are listed only for the coming week, so beyond it the walk infers
    last week's man by id and the schedule has no name to offer.
    """
    listed = games.iloc[index].get(f"{side}_qb_name")
    if isinstance(listed, str) and listed:
        return listed
    if not isinstance(starter_id, str) or passers.empty:
        return None
    known = passers.loc[passers["passer_player_id"] == starter_id, "name"]
    return str(known.iloc[-1]) if len(known) else None


def slate(games: pd.DataFrame, frame: pd.DataFrame, *, season: int, week: int) -> pd.DataFrame:
    """Every unfinished game of a week, projected from one fit on finished games.

    The closing-line scoreboard needs a few hundred games before it says
    anything, and the Browns play seventeen; the league plays about 270, and
    their lines are free. Only margin and total are projected -- movement of
    the line toward or away from the model needs nothing more.
    """
    finished = games["finished"].to_numpy(dtype=bool)
    target = (~finished) & (games["season"].to_numpy() == season)         & (games["week"].to_numpy() == week)
    columns = ["game_id", "season", "week", "home_team", "away_team", "kickoff_utc",
               "projected_margin", "projected_total"]
    if not target.any():
        return pd.DataFrame(columns=columns)
    rows = model_mod.training_rows(games)
    spread = model_mod.fit_spread(frame, games, rows)
    total = model_mod.fit_total(frame, games, rows)
    out = games.loc[target, ["game_id", "season", "week", "home_team", "away_team",
                             "kickoff_utc"]].copy()
    out["projected_margin"] = spread.predict(
        frame.loc[target, list(model_mod.SPREAD_FEATURES)].to_numpy(dtype=float))
    out["projected_total"] = total.predict(
        frame.loc[target, list(model_mod.TOTAL_FEATURES)].to_numpy(dtype=float))
    return out[columns].reset_index(drop=True)
