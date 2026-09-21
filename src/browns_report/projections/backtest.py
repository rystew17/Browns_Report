"""How the projections have actually done, on seasons they never saw.

Out of sample at every level, because a backtest that fits anything on the
season it scores flatters the model in ways that are hard to see afterwards:

1. The walks (Elo, quarterbacks, scoring) are sequential, so every pre-game
   figure is built from earlier games only.
2. The linear weights projecting season S are fitted on seasons before S.
3. The residual spread and key-number weights used to score season S are
   fitted on the *held-out* residuals of seasons before S -- not on in-sample
   ones, which are narrower than the truth.

Every model is measured against the closing line, which nflverse carries for
every game back to 1999. The line is never an input: it is the bar.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from browns_report.projections import distribution as dist_mod
from browns_report.projections import model as model_mod

FIRST_TEST_SEASON = 2012
# Key-number weights come from 2015 on: the extra point moved back that year
# and changed how often six- and eight-point margins happen.
FIRST_WEIGHT_SEASON = 2015
# Seasons of held-out residuals a probability model needs before it is scored.
MIN_PROBABILITY_HISTORY = 2
# Finished games a season's model must be fitted on before it projects anything.
MIN_TRAINING_GAMES = 200


def _no_vig(home_ml: np.ndarray, away_ml: np.ndarray) -> np.ndarray:
    """The market's win probability with its margin removed.

    `np.where` evaluates both branches, so a line of exactly -100 divides by
    zero in the branch it then discards; the warning is silenced, not the case.
    """
    def implied(ml):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(ml < 0, -ml / (-ml + 100.0), 100.0 / (ml + 100.0))
    home, away = implied(home_ml), implied(away_ml)
    with np.errstate(divide="ignore", invalid="ignore"):
        return home / (home + away)


def _log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


@dataclass
class SeasonScore:
    season: int
    games: int
    spread_error: float
    market_spread_error: float
    total_error: float
    market_total_error: float
    win_log_loss: float | None = None
    market_win_log_loss: float | None = None


@dataclass
class BacktestResult:
    first_season: int
    last_season: int
    games: int
    spread_error: float
    market_spread_error: float
    spread_rmse: float
    spread_bias: float
    total_error: float
    market_total_error: float
    win_log_loss: float | None
    market_win_log_loss: float | None
    coin_log_loss: float
    cover_log_loss: float | None
    push_rate_on_3_or_7: dict[str, float] = field(default_factory=dict)
    exact_three: dict[str, float] = field(default_factory=dict)
    residual_sd: float = 0.0
    total_residual_sd: float = 0.0
    seasons: list[SeasonScore] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def run(games: pd.DataFrame, frame: pd.DataFrame, *, first_test: int = FIRST_TEST_SEASON,
        last_test: int | None = None) -> tuple[BacktestResult, pd.DataFrame]:
    """Walk forward one season at a time; returns the summary and every game's projection."""
    finished = games["finished"].to_numpy(dtype=bool)
    season = games["season"].to_numpy()
    last_test = last_test or int(season[finished].max())
    spread_pred = np.full(len(games), np.nan)
    total_pred = np.full(len(games), np.nan)

    for year in range(first_test, last_test + 1):
        rows = model_mod.training_rows(games, before_season=year)
        target = finished & (season == year)
        if not target.any() or rows.sum() < MIN_TRAINING_GAMES:
            continue
        spread = model_mod.fit_spread(frame, games, rows)
        total = model_mod.fit_total(frame, games, rows)
        spread_pred[target] = spread.predict(frame.loc[target, list(model_mod.SPREAD_FEATURES)].to_numpy())
        total_pred[target] = total.predict(frame.loc[target, list(model_mod.TOTAL_FEATURES)].to_numpy())

    result = games["result"].to_numpy(dtype=float)
    total_pts = games["total"].to_numpy(dtype=float)
    line = games["spread_line"].to_numpy(dtype=float)
    total_line = games["total_line"].to_numpy(dtype=float)
    market_win = _no_vig(games["home_moneyline"].to_numpy(dtype=float),
                         games["away_moneyline"].to_numpy(dtype=float))
    won = np.where(result > 0, 1.0, np.where(result < 0, 0.0, 0.5))

    win_prob = np.full(len(games), np.nan)
    cover_prob = np.full(len(games), np.nan)
    push_prob = np.full(len(games), np.nan)
    three_prob = np.full(len(games), np.nan)
    scored = finished & np.isfinite(spread_pred)

    # Probability layer: fitted on earlier seasons' held-out residuals only.
    for year in range(first_test, last_test + 1):
        target = scored & (season == year)
        history = scored & (season < year)
        if not target.any() or len(set(season[history])) < MIN_PROBABILITY_HISTORY:
            continue
        sd = float(np.std(result[history] - spread_pred[history]))
        weighting = history & (season >= FIRST_WEIGHT_SEASON)
        weights = (dist_mod.fit_weights(spread_pred[weighting], result[weighting], sd)
                   if weighting.sum() >= 250 else np.ones(dist_mod.MAX_MARGIN + 1))
        margins = dist_mod.MarginDistribution(sd=sd, weights=weights)
        win_prob[target] = margins.win_probability(spread_pred[target])
        covers, pushes = margins.cover(spread_pred[target], line[target])
        cover_prob[target] = covers / np.clip(1 - pushes, 1e-9, None)
        push_prob[target] = pushes
        three_prob[target] = margins.exact(spread_pred[target], 3) + margins.exact(spread_pred[target], -3)

    test = scored & (season >= first_test) & (season <= last_test)
    if not test.any():
        raise ValueError(
            f"no season in {first_test}-{last_test} could be projected: each needs "
            f"{MIN_TRAINING_GAMES} finished games from {model_mod.FIRST_FIT_SEASON} on "
            f"before it to fit on")
    error = result[test] - spread_pred[test]
    probs = test & np.isfinite(win_prob)
    with_market = probs & np.isfinite(market_win)
    no_push = probs & (result != line)
    on_key = probs & np.isin(np.abs(line), [3, 7])

    seasons = []
    for year in sorted(set(season[test])):
        m = test & (season == year)
        mp = with_market & (season == year)
        seasons.append(SeasonScore(
            season=int(year), games=int(m.sum()),
            spread_error=float(np.abs(result[m] - spread_pred[m]).mean()),
            market_spread_error=float(np.abs(result[m] - line[m]).mean()),
            total_error=float(np.abs(total_pts[m] - total_pred[m]).mean()),
            market_total_error=float(np.abs(total_pts[m] - total_line[m]).mean()),
            win_log_loss=_log_loss(win_prob[mp], won[mp]) if mp.any() else None,
            market_win_log_loss=_log_loss(market_win[mp], won[mp]) if mp.any() else None))

    summary = BacktestResult(
        first_season=int(min(set(season[test]))), last_season=int(max(set(season[test]))),
        games=int(test.sum()),
        spread_error=float(np.abs(error).mean()),
        market_spread_error=float(np.abs(result[test] - line[test]).mean()),
        spread_rmse=float(np.sqrt((error ** 2).mean())),
        spread_bias=float(error.mean()),
        total_error=float(np.abs(total_pts[test] - total_pred[test]).mean()),
        market_total_error=float(np.abs(total_pts[test] - total_line[test]).mean()),
        win_log_loss=_log_loss(win_prob[with_market], won[with_market]) if with_market.any() else None,
        market_win_log_loss=_log_loss(market_win[with_market], won[with_market]) if with_market.any() else None,
        coin_log_loss=float(np.log(2)),
        cover_log_loss=(_log_loss(cover_prob[no_push], (result[no_push] > line[no_push]).astype(float))
                        if no_push.any() else None),
        push_rate_on_3_or_7={"predicted": float(np.nanmean(push_prob[on_key])),
                             "observed": float((result[on_key] == line[on_key]).mean())} if on_key.any() else {},
        exact_three={"predicted": float(np.nanmean(three_prob[probs])),
                     "observed": float((np.abs(result[probs]) == 3).mean())} if probs.any() else {},
        residual_sd=float(np.std(error)),
        total_residual_sd=float(np.std(total_pts[test] - total_pred[test])),
        seasons=seasons,
    )
    projections = games[["game_id", "season", "home_team", "away_team", "result", "spread_line",
                         "total", "total_line"]].copy()
    projections["projected_margin"] = spread_pred
    projections["projected_total"] = total_pred
    projections["home_win_probability"] = win_prob
    return summary, projections


def ceiling(games: pd.DataFrame, held_out: pd.DataFrame) -> pd.DataFrame:
    """How much of the possible gain over "the home team wins" the model and
    the closing line each captured, season by season.

    The ceiling is an oracle that cheats: it picks the team with the better
    *final* point differential for the season, which no honest model can know.
    Its lift over the home-team baseline is what that season's spread of
    talent allowed, so a season where the model's accuracy fell is read
    against a ceiling that may have fallen with it -- the Guardians model's
    "decline" from 59% to 55% turned out to be exactly that.

    Measured 2012-2025 (3,816 games without a tie): baseline 55.6%, oracle
    69.5%, model 65.1% (68% of the ceiling's lift), closing line 66.4% (78%).
    The model's gap to the ceiling has no trend (r = -0.08, p = 0.79).
    """
    finished = games[games["finished"]]
    differential: dict[tuple[int, str], float] = {}
    for side, sign in (("home_team", 1.0), ("away_team", -1.0)):
        for key, value in (finished.groupby(["season", side])["result"].sum() * sign).items():
            differential[key] = differential.get(key, 0.0) + float(value)
    scored = held_out[np.isfinite(held_out["projected_margin"]) & held_out["result"].notna()
                      & (held_out["result"] != 0)]
    home_won = scored["result"].to_numpy() > 0
    home_better = np.array([differential.get((s, h), 0.0) >= differential.get((s, a), 0.0)
                            for s, h, a in zip(scored["season"], scored["home_team"],
                                               scored["away_team"])])
    hits = pd.DataFrame({
        "season": scored["season"].to_numpy(),
        "baseline": home_won,
        "oracle": home_better == home_won,
        "model": (scored["projected_margin"].to_numpy() > 0) == home_won,
        "market": (scored["spread_line"].to_numpy() > 0) == home_won,
    })
    out = hits.groupby("season").mean() * 100
    out.insert(0, "games", hits.groupby("season").size())
    out["ceiling"] = out["oracle"] - out["baseline"]
    out["model_share"] = (out["model"] - out["baseline"]) / out["ceiling"]
    out["market_share"] = (out["market"] - out["baseline"]) / out["ceiling"]
    return out.reset_index()
