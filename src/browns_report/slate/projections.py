"""Every game of a week, projected from one fit.

This is where the slate report earns its build time. A projection splits into
an expensive half that does not depend on the game (the feature walk over
twenty-seven seasons and the walk-forward backtest) and a cheap half that
does (two ridge solves and a possession simulation). `engine.fit` is called
once here and `engine.project_one` once per game, so a fourteen-game slate
costs about what one Browns build costs, not fourteen of them.

Two things have to happen before the fit, not after:

* **Every forecast is applied first.** Wind is a feature of the totals model,
  so it has to sit in the games frame the single feature walk reads. Applying
  a game's forecast after the fit would leave its own projection reading the
  typical 8 mph.
* **The fit is cut at the earliest game of the slate.** The backtest tests
  seasons up to this one minus one, so every game of the week shares its
  record; cutting at the earliest target keeps a Thursday result out of a
  Sunday fit, exactly as projecting that Thursday game alone would.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from browns_report.projections import attach as attach_mod
from browns_report.projections import drives as drives_mod
from browns_report.projections import engine, history


@dataclass
class SlateProjections:
    """One fit, and a projection for every game it covered."""

    fit: engine.Fit
    games: pd.DataFrame = field(repr=False)          # the history the fit read
    passers: pd.DataFrame = field(repr=False)
    by_game: dict[str, engine.Projection] = field(default_factory=dict, repr=False)
    warnings: list[str] = field(default_factory=list)

    def get(self, game_id: str) -> engine.Projection | None:
        return self.by_game.get(game_id)


def project_slate(corpus, slate, *, as_of: datetime, cache_dir: Path,
                  forecasts: dict[str, dict] | None = None) -> SlateProjections:
    """Project every unfinished game of `slate`, from one history load and fit.

    `forecasts` maps a game id to its NWS kickoff-hour forecast, for the games
    a forecast applies to. Raises the same errors `engine.project` does when
    history cannot be loaded at all; a single game that cannot be projected is
    recorded as a warning and left out.
    """
    past = history.load(corpus, as_of=as_of, cache_dir=cache_dir, last_season=slate.season)
    games = past.games
    for game_id, forecast in (forecasts or {}).items():
        games = attach_mod.with_forecast(games, game_id, forecast)

    targets = [gid for gid in slate.to_project["game_id"] if gid in set(games["game_id"])]
    warnings = [f"not in the projection history: {gid}"
                for gid in slate.to_project["game_id"] if gid not in set(games["game_id"])]
    if not targets:
        raise ValueError(f"no game of week {slate.week} can be projected")

    indexes = {gid: int(np.flatnonzero(games["game_id"].to_numpy() == gid)[0])
               for gid in targets}
    drive_rows = drives_mod.cached_drives(
        corpus, list(range(max(history.FIRST_PBP_SEASON, slate.season - 5), slate.season)),
        cache_dir)
    fitted = engine.fit(games, past.passers, season=slate.season,
                        before_index=min(indexes.values()), drive_rows=drive_rows)

    by_game: dict[str, engine.Projection] = {}
    for game_id in targets:
        try:
            by_game[game_id] = engine.project_one(fitted, game_id)
        except (KeyError, ValueError) as exc:  # one game never costs the slate
            warnings.append(f"no projection for {game_id}: {exc}")
    return SlateProjections(fit=fitted, games=games, passers=past.passers,
                            by_game=by_game, warnings=warnings)
