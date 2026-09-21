"""The features each projection uses, and the linear layer that weighs them.

Every feature here earned its place on held-out seasons; the ones that did not
are listed so nobody re-adds them on instinct.

**Spread** (held out 2018-2025, mean absolute error; closing line 9.83):

    margin Elo alone                          10.20
    + quarterback against usual starter       10.16
    + the two quarterbacks against each other 10.10

Tried and dropped, each moving error by 0.002 or less once quarterbacks were in:
team EPA per play, pass and run EPA split by offense and defense, competitive-
game-state EPA, success rate, rest difference, byes, short weeks. Divisional
games need no adjustment (result on projection slope 0.98 for both).

**Total** (held out 2018-2025; closing total 10.42):

    scoring ratings alone                     10.73
    + indoor + wind                           10.66
    + the two quarterbacks summed             10.55

Tried and dropped: pace (plays per game), cold. Wind and indoor matter for
totals where they did nothing for margins.

Weights are fitted by ridge regression on standardised features. The spread
model has no intercept and does not centre its features, so a feature's
contribution is exactly its coefficient times its own value: an evenly matched
game at a neutral site projects to zero, and the drivers a reader sees sum to
the projection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from browns_report.projections import elo as elo_mod
from browns_report.projections import quarterbacks as qb_mod
from browns_report.projections import scoring as scoring_mod

# The first season a model is fitted on. 2009 is the first with play-by-play,
# so its quarterback ratings are still burning in.
FIRST_FIT_SEASON = 2010

SPREAD_FEATURES = ("home_field", "strength", "qb_against_usual", "qb_matchup")
TOTAL_FEATURES = ("scoring", "indoor", "wind", "qb_combined")

# Singular throughout: the driver sentences say "{label} is worth", and a plural
# label ("Starting quarterbacks ... accounts for") put a grammar error on the page.
SPREAD_LABELS = {
    "home_field": "Home field",
    "strength": "Team strength from results",
    "qb_against_usual": "Each team's starter against its usual quarterback",
    "qb_matchup": "The quarterback matchup",
}

SPREAD_ALPHA = 10.0
TOTAL_ALPHA = 1.0
# A game with no wind figure takes a typical breeze: 8.0 mph is the median of
# the recorded wind in finished open-air games, 1999-2025 (recorded for 95% of
# them; the mean is 8.5). Checked against the corpus on 2026-09-20.
DEFAULT_WIND = 8.0


@dataclass(frozen=True)
class Params:
    elo: elo_mod.EloParams = elo_mod.EloParams()
    quarterbacks: qb_mod.QuarterbackParams = qb_mod.QuarterbackParams()
    scoring: scoring_mod.ScoringParams = scoring_mod.ScoringParams()


def features(games: pd.DataFrame, passers: pd.DataFrame, params: Params = Params()) -> pd.DataFrame:
    """One row per game of pre-game features, aligned with `games`."""
    elo = elo_mod.walk(games, params.elo)
    qbs = qb_mod.walk(games, passers, params.quarterbacks)
    scoring = scoring_mod.walk(games, params.scoring)
    indoor = indoor_share(games)
    wind = pd.to_numeric(games["wind"], errors="coerce").to_numpy(dtype=float)
    wind = (1.0 - indoor) * np.where(np.isfinite(wind), wind, DEFAULT_WIND)
    frame = pd.DataFrame({
        "home_field": elo.home_field,
        "strength": elo.edge,
        "qb_against_usual": qbs.adjustment,
        "qb_matchup": qbs.gap,
        "scoring": scoring.expected_total,
        "indoor": indoor,
        "wind": wind,
        "qb_combined": qbs.total,
        "home_starter": qbs.home_starter,
        "away_starter": qbs.away_starter,
        "home_qb_rating": qbs.home_rating,
        "away_qb_rating": qbs.away_rating,
    })
    return frame


def indoor_share(games: pd.DataFrame) -> np.ndarray:
    """1 under a roof, 0 in the open, and for a retractable roof not yet decided
    the share of that stadium's earlier games played closed.

    The model learns from games whose roof was recorded open or closed, but
    before kickoff the schedule leaves a retractable roof blank, which read as
    open air: a projection priced a game the stadium plays closed nearly nine
    times in ten (2015-2025) as if it were outdoors in an 8 mph breeze.
    """
    roof = games["roof"].fillna("outdoors").astype(str).str.lower().to_numpy()
    stadium = (games["stadium_id"].astype(str).to_numpy() if "stadium_id" in games
               else np.full(len(games), ""))
    finished = games["finished"].to_numpy(dtype=bool)
    out = np.where(np.isin(roof, ["dome", "closed"]), 1.0, 0.0)
    closed: dict[str, list[int]] = {}
    league = [0, 0]
    for i in range(len(games)):
        if roof[i] == "":
            seen = closed.get(stadium[i])
            counts = seen if seen and seen[1] else league
            out[i] = counts[0] / counts[1] if counts[1] else 0.0
        elif finished[i] and roof[i] in ("open", "closed"):
            counts = closed.setdefault(stadium[i], [0, 0])
            shut = int(roof[i] == "closed")
            counts[0] += shut; counts[1] += 1
            league[0] += shut; league[1] += 1
    return out


@dataclass
class LinearModel:
    names: tuple[str, ...]
    beta: np.ndarray          # on the scaled features
    center: np.ndarray
    scale: np.ndarray
    intercept: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept + ((np.atleast_2d(X) - self.center) / self.scale) @ self.beta

    def contributions(self, x: np.ndarray) -> dict[str, float]:
        """Each feature's share of one prediction, in the target's own units."""
        parts = (np.asarray(x, dtype=float) - self.center) / self.scale * self.beta
        return dict(zip(self.names, map(float, parts)))

    def raw_coefficients(self) -> dict[str, float]:
        """Points per unit of each feature, for the record."""
        return dict(zip(self.names, map(float, self.beta / self.scale)))


def fit_ridge(X: np.ndarray, y: np.ndarray, names, *, alpha: float,
              intercept: bool) -> LinearModel:
    """Ridge on standardised features.

    With `intercept` off the features are scaled but not centred, which keeps a
    feature's contribution proportional to its own value -- the property the
    spread drivers need.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0
    if intercept:
        center = X.mean(axis=0)
        Z = (X - center) / scale
        offset = float(y.mean())
        target = y - offset
    else:
        center = np.zeros(X.shape[1])
        Z = X / scale
        offset = 0.0
        target = y
    beta = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ target)
    return LinearModel(names=tuple(names), beta=beta, center=center, scale=scale,
                       intercept=offset)


def training_rows(games: pd.DataFrame, before_season: int | None = None,
                  before_index: int | None = None) -> np.ndarray:
    """Finished games a model may learn from."""
    mask = games["finished"].to_numpy(dtype=bool) & (games["season"].to_numpy() >= FIRST_FIT_SEASON)
    if before_season is not None:
        mask &= games["season"].to_numpy() < before_season
    if before_index is not None:
        mask &= np.arange(len(games)) < before_index
    return mask


def fit_spread(frame: pd.DataFrame, games: pd.DataFrame, rows: np.ndarray) -> LinearModel:
    return fit_ridge(frame.loc[rows, list(SPREAD_FEATURES)].to_numpy(),
                     games.loc[rows, "result"].to_numpy(), SPREAD_FEATURES,
                     alpha=SPREAD_ALPHA, intercept=False)


def fit_total(frame: pd.DataFrame, games: pd.DataFrame, rows: np.ndarray) -> LinearModel:
    return fit_ridge(frame.loc[rows, list(TOTAL_FEATURES)].to_numpy(),
                     games.loc[rows, "total"].to_numpy(), TOTAL_FEATURES,
                     alpha=TOTAL_ALPHA, intercept=True)
