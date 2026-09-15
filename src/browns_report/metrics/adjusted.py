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
from sklearn.linear_model import Ridge

RIDGE_ALPHA = 250.0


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

    model = Ridge(alpha=alpha, fit_intercept=True, solver="auto")
    model.fit(design, p["epa"].to_numpy(dtype=float))
    coef = model.coef_
    return pd.DataFrame({
        "team": teams,
        "off_adj": model.intercept_ + coef[:k],
        "def_adj": model.intercept_ + coef[k:2 * k],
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
