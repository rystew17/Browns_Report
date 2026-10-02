"""Opponent-adjusted EPA per play, and strength of schedule.

Raw EPA/play rewards a team for its schedule. Adjusted EPA/play fits every
scrimmage play at once:

    epa = intercept + offense[posteam] + defense[defteam] + home * is_home + noise

by ridge regression, so a team's offense rating is what it produced net of
the defenses it faced, and its defense rating what it allowed net of the
offenses. Ratings are reported on the EPA/play scale: intercept + effect.

**Ridge penalty.** `RIDGE_ALPHA` pulls every team effect toward zero in
proportion to how few plays support it, which matters most early in a
season, when one game against a strong defense would otherwise define an
offense. The value is a tuning constant; the projection backtests (Stage 7)
are where it gets measured rather than chosen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

RIDGE_ALPHA = 250.0


def _ridge(design, target: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Ridge with an unpenalised intercept, solved on the normal equations.

    The same fit scikit-learn's `Ridge(fit_intercept=True)` performs, written
    out: the design is sparse and only sixty-five columns wide, so the normal
    equations are a 65x65 solve and the centring never densifies anything.

        minimise  ||y - (X b + c)||^2 + alpha ||b||^2

    Centre X and y, solve (Xc'Xc + alpha I) b = Xc' yc, then c = mean(y) -
    mean(X) . b. Written here rather than imported because scikit-learn is a
    binary dependency for one call, and on 2026-10-02 Windows Application
    Control blocked its _liblinear DLL, which stopped every local build.
    """
    rows = design.shape[0]
    gram = np.asarray((design.T @ design).todense(), dtype=float)
    cross = np.asarray(design.T @ target, dtype=float).ravel()
    means = np.asarray(design.mean(axis=0), dtype=float).ravel()
    target_mean = float(target.mean())
    centred_gram = gram - rows * np.outer(means, means)
    centred_cross = cross - rows * means * target_mean
    beta = np.linalg.solve(centred_gram + alpha * np.eye(design.shape[1]), centred_cross)
    return beta, target_mean - float(means @ beta)


def adjusted_epa(plays: pd.DataFrame, *, mask: str = "is_scrimmage",
                 alpha: float = RIDGE_ALPHA) -> pd.DataFrame:
    """Adjusted offense and defense EPA/play per team over the given plays.

    `mask` selects the plays: "is_scrimmage" for all plays, "is_dropback" or
    "is_designed_run" for the pass and run units.
    """
    p = plays[plays[mask] & plays["posteam"].notna() & plays["defteam"].notna()]
    teams = sorted(set(p["posteam"]) | set(p["defteam"]))
    if not len(p):
        return pd.DataFrame(columns=["team", "off_adj", "def_adj", "off_plays", "def_plays"])
    index = {team: i for i, team in enumerate(teams)}
    n, k = len(p), len(teams)
    rows = np.arange(n)
    off = sparse.csr_matrix((np.ones(n), (rows, p["posteam"].map(index).to_numpy())), shape=(n, k))
    dfn = sparse.csr_matrix((np.ones(n), (rows, p["defteam"].map(index).to_numpy())), shape=(n, k))
    home = sparse.csr_matrix(
        (p["posteam"] == p["home_team"]).to_numpy(dtype=float).reshape(-1, 1))
    design = sparse.hstack([off, dfn, home]).tocsr()

    coef, intercept = _ridge(design, p["epa"].to_numpy(dtype=float), alpha)
    return pd.DataFrame({
        "team": teams,
        "off_adj": intercept + coef[:k],
        "def_adj": intercept + coef[k:2 * k],
        "off_plays": p.groupby("posteam").size().reindex(teams).fillna(0).to_numpy(),
        "def_plays": p.groupby("defteam").size().reindex(teams).fillna(0).to_numpy(),
    })


def strength_of_schedule(games: pd.DataFrame, adjusted: pd.DataFrame) -> pd.DataFrame:
    """Mean adjusted rating of the opponents each team has faced.

    `opp_def_adj` is the average defense faced (higher = weaker defenses);
    `opp_off_adj` the average offense faced (higher = stronger offenses).
    `games` is `results.team_games` for the window.
    """
    ratings = adjusted.set_index("team")
    faced = games[["team", "opponent"]].copy()
    faced["opp_def_adj"] = faced["opponent"].map(ratings["def_adj"])
    faced["opp_off_adj"] = faced["opponent"].map(ratings["off_adj"])
    return faced.groupby("team", sort=True)[["opp_def_adj", "opp_off_adj"]].mean().reset_index()
