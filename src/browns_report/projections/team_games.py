"""One row per team per game: how its offense did, and what its defense allowed.

The projection's team strength comes from final margins (Elo). A margin is one
number a game, and most of what happened is thrown away: a team that moved the
ball all afternoon and lost on two turnovers rates the same as one that was
beaten soundly. Expected points added per play keeps the rest of it, and it is
the input the opponent-adjusted ratings in `projections.adjusted` fit on.

Offense is the team with the ball; the same rows read the other way are what
its opponent's defense allowed, so nothing is counted twice and no row is
invented. Preseason is excluded here as everywhere.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from browns_report.projections.cache import cache_key, stamp_matches

TEAM_GAME_COLUMNS = ["game_id", "season", "season_type", "posteam", "defteam", "epa",
                     "play_type", "qb_dropback"]
SCRIMMAGE = ("run", "pass")


def team_games(pbp: pd.DataFrame) -> pd.DataFrame:
    """Offensive plays and EPA per team-game, with the defensive side joined on."""
    columns = ["game_id", "season", "team", "opponent", "plays", "epa", "dropbacks",
               "dropback_epa", "rushes", "rush_epa", "plays_allowed", "epa_allowed",
               "dropback_epa_allowed", "rush_epa_allowed"]
    if pbp.empty:
        return pd.DataFrame(columns=columns)
    plays = pbp[pbp["season_type"].isin(["REG", "POST"]) & pbp["posteam"].notna()
                & pbp["play_type"].isin(SCRIMMAGE) & pbp["epa"].notna()].copy()
    plays["dropback"] = plays["qb_dropback"].fillna(0).eq(1)
    plays["rush"] = ~plays["dropback"]
    grouped = plays.groupby(["game_id", "season", "posteam", "defteam"], sort=False)
    offense = grouped.apply(lambda part: pd.Series({
        "plays": len(part),
        "epa": part["epa"].sum(),
        "dropbacks": int(part["dropback"].sum()),
        "dropback_epa": part.loc[part["dropback"], "epa"].sum(),
        "rushes": int(part["rush"].sum()),
        "rush_epa": part.loc[part["rush"], "epa"].sum(),
    }), include_groups=False).reset_index()
    offense = offense.rename(columns={"posteam": "team", "defteam": "opponent"})
    allowed = offense.rename(columns={
        "team": "opponent", "opponent": "team", "plays": "plays_allowed",
        "epa": "epa_allowed", "dropback_epa": "dropback_epa_allowed",
        "rush_epa": "rush_epa_allowed"})
    merged = offense.merge(
        allowed[["game_id", "team", "plays_allowed", "epa_allowed",
                 "dropback_epa_allowed", "rush_epa_allowed"]],
        on=["game_id", "team"], how="left")
    return merged[columns]


def cached_team_games(corpus, seasons: list[int], cache_dir) -> pd.DataFrame:
    """Team-game rows per season, rebuilt when the source or this code changes."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for season in seasons:
        if not corpus.path("pbp", season).exists():
            continue
        manifest = corpus.manifest("pbp", season)
        target = cache_dir / f"team_games_{season}.parquet"
        stamp = cache_dir / f"team_games_{season}.json"
        key = {"sha256": manifest["sha256"], "columns": cache_key(TEAM_GAME_COLUMNS, team_games)}
        if target.exists() and stamp.exists() and stamp_matches(stamp, key):
            corpus.used[f"pbp/{season}"] = manifest
            frames.append(pd.read_parquet(target))
            continue
        rows = team_games(corpus.read("pbp", season, columns=TEAM_GAME_COLUMNS, refresh=False))
        rows.to_parquet(target, index=False)
        stamp.write_text(json.dumps({"season": season, **key}))
        frames.append(rows)
    if not frames:
        return team_games(pd.DataFrame(columns=TEAM_GAME_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def per_play(rows: pd.DataFrame) -> pd.DataFrame:
    """The same rows as rates, which is what a rating is fitted on."""
    out = rows.copy()
    for name, total, count in (("off_epa", "epa", "plays"),
                               ("def_epa", "epa_allowed", "plays_allowed"),
                               ("off_pass_epa", "dropback_epa", "dropbacks"),
                               ("off_rush_epa", "rush_epa", "rushes")):
        out[name] = np.where(out[count] > 0, out[total] / out[count].replace(0, np.nan), np.nan)
    return out
