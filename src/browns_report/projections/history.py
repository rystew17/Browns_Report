"""The game history every projection engine walks.

One frame, one row per game, in kickoff order. Finished games carry their
result; games not yet final do not. Every engine walks the frame forward and
updates only on a game with a result, which is what makes each pre-game figure
leak-free without any as-of bookkeeping: a game's projection can only have seen
games that were final before it kicked off.

A game counts as finished by the same rule the report uses everywhere else
(`ingest.boundaries.finished_games`): competitive, scored, and past kickoff by
the final buffer as of the build's cutoff. Rebuilding an old report therefore
projects exactly what could have been projected then.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from browns_report.ingest import boundaries
from browns_report.projections.cache import cache_key, stamp_matches

# Play-by-play with the fields the quarterback ratings need is on the corpus from
# here on. Schedules go back to 1999, so Elo burns in long before this.
FIRST_PBP_SEASON = 2009
DEFAULT_KICKOFF = "13:00"

GAME_COLUMNS = [
    "game_id", "season", "game_type", "week", "gameday", "kickoff_utc",
    "home_team", "away_team", "home_score", "away_score", "result", "total",
    "location", "spread_line", "total_line", "home_moneyline", "away_moneyline",
    "home_spread_odds", "away_spread_odds", "over_odds", "under_odds",
    "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name",
    "home_rest", "away_rest", "div_game", "roof", "temp", "wind", "stadium_id",
]
# Conditions nflverse records once a game is played. Before then a live build
# has only a forecast, so a rebuild must not read the measurement either.
MEASURED_CONDITIONS = ("temp", "wind")
DECIDED_ROOFS = ("open", "closed")

PASSER_COLUMNS = ["game_id", "season", "season_type", "posteam", "passer_player_id",
                  "passer_player_name", "qb_dropback", "qb_epa", "two_point_attempt"]


def games(schedule: pd.DataFrame, *, as_of: datetime) -> pd.DataFrame:
    """Every competitive game in kickoff order, with `finished` marking results.

    A scored game that kicked off after `as_of` is kept but *not* finished: its
    score is withheld from the walk, so a rebuilt report cannot see the future.
    """
    frame = boundaries.competitive_games(schedule)
    # Every 1999 game lacks a kickoff time. The report's boundary rule rightly
    # refuses a game it cannot place, which dropped all 259 of them -- and a
    # missing kickoff sorts last, so they would also have been walked *after*
    # 2026, regressing every rating at the end of history. A game final for
    # decades only needs its date to be ordered, so it takes the usual 1pm slot.
    frame = frame.assign(gametime=frame["gametime"].fillna(DEFAULT_KICKOFF))
    frame = boundaries.with_kickoffs(frame)
    final_ids = set(boundaries.finished_games(frame, as_of=as_of)["game_id"])
    frame = frame[[c for c in GAME_COLUMNS if c in frame.columns]].copy()
    frame["finished"] = frame["game_id"].isin(final_ids)
    for column in ("home_score", "away_score", "result", "total"):
        frame.loc[~frame["finished"], column] = np.nan
    for column in MEASURED_CONDITIONS:
        if column in frame.columns:
            frame.loc[~frame["finished"], column] = np.nan
    # A retractable roof is decided on the day; before it the schedule leaves it blank.
    if "roof" in frame.columns:
        frame.loc[~frame["finished"] & frame["roof"].isin(DECIDED_ROOFS), "roof"] = ""
    frame["neutral"] = frame["location"].eq("Neutral")
    frame = frame.sort_values(["kickoff_utc", "game_id"], kind="mergesort")
    return frame.reset_index(drop=True)


def passer_games(pbp: pd.DataFrame) -> pd.DataFrame:
    """Each passer's dropbacks and summed QB EPA per game.

    QB EPA rather than EPA, because it charges the quarterback for his sacks and
    scrambles without charging him for a receiver's fumble after the catch. Two-
    point tries are excluded, as they are from every rate in the report.
    """
    plays = pbp[pbp["season_type"].isin(["REG", "POST"])
                & pbp["qb_dropback"].eq(1)
                & ~pbp["two_point_attempt"].eq(1)
                & pbp["passer_player_id"].notna()
                & pbp["qb_epa"].notna()]
    if plays.empty:
        return pd.DataFrame(columns=["game_id", "season", "posteam", "passer_player_id",
                                     "name", "dropbacks", "qb_epa"])
    return (plays.groupby(["game_id", "season", "posteam", "passer_player_id"], sort=True)
            .agg(name=("passer_player_name", "first"),
                 dropbacks=("qb_epa", "size"),
                 qb_epa=("qb_epa", "sum"))
            .reset_index())


@dataclass
class History:
    games: pd.DataFrame
    passers: pd.DataFrame
    seasons: tuple[int, int]

    @property
    def fingerprint(self) -> str:
        """Identifies the inputs, so derived results can be cached against them."""
        import hashlib

        digest = hashlib.sha256()
        finished = self.games[self.games["finished"]]
        digest.update(",".join(finished["game_id"]).encode())
        digest.update(str(len(self.passers)).encode())
        digest.update(str(float(self.passers["qb_epa"].sum())).encode())
        return digest.hexdigest()[:16]


def _cached_passers(corpus, seasons: list[int], cache_dir: Path) -> pd.DataFrame:
    """Passer-game rows, rebuilt only when a source file's hash changes.

    Eighteen seasons of play-by-play take about a minute to read. The cache is
    keyed on the sha256 of every source file, so a re-published season rebuilds
    and nothing else does.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for season in seasons:
        path = corpus.path("pbp", season)
        if not path.exists():
            continue
        sha = corpus.manifest("pbp", season)["sha256"]
        target = cache_dir / f"passers_{season}.parquet"
        stamp = cache_dir / f"passers_{season}.json"
        key = {"sha256": sha, "columns": cache_key(PASSER_COLUMNS, passer_games)}
        if target.exists() and stamp.exists() and stamp_matches(stamp, key):
            # A cache hit skips reading the play-by-play, so its manifest is
            # recorded by hand: the projection still rests on that file, and the
            # report's audit appendix has to say so.
            corpus.used[f"pbp/{season}"] = corpus.manifest("pbp", season)
            frames.append(pd.read_parquet(target))
            continue
        pbp = corpus.read("pbp", season, columns=PASSER_COLUMNS, refresh=False)
        rows = passer_games(pbp)
        rows.to_parquet(target, index=False)
        stamp.write_text(json.dumps({"season": season, **key}))
        frames.append(rows)
    if not frames:
        return passer_games(pd.DataFrame(columns=PASSER_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def load(corpus, *, as_of: datetime, cache_dir: Path, last_season: int) -> History:
    schedule = corpus.read("schedules", refresh=False)
    seasons = list(range(FIRST_PBP_SEASON, last_season + 1))
    return History(games=games(schedule, as_of=as_of),
                   passers=_cached_passers(corpus, seasons, cache_dir),
                   seasons=(int(schedule["season"].min()), last_season))
