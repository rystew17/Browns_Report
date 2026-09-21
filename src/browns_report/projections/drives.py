"""Drive-level team ratings: the candidate finer-grained model.

A season is 272 games but about 6,000 drives, and a game's score is mostly the
sum of its drives. Rating each team per drive, against what a drive from that
starting spot is usually worth, separates three things a points-per-game
rating mixes together:

* **offense** -- points a team's drives score above what their starting spots
  are worth, against an average defense;
* **defense** -- the same, allowed;
* **field position** -- how much better than average the spots a team's own
  drives start from are (its defense, special teams and turnovers at work).

A drive's value is its net points: what the offense scored on it (touchdown
plus the try, or a field goal) less anything the defense scored on it (a
return touchdown, a safety). Drives with no scrimmage snap -- a kickoff
returned for a touchdown -- are left out of the ratings; they still count in
every final score.

**Garbage time** (the Guardians handoff: a team's scoring is censored by the
score) is a variant, not an assumption: `competitive_only` drops drives that
start in the fourth quarter with the offense more than 16 points ahead or
behind, and drives that are nothing but kneels and spikes. Whether that helps
is measured, not argued.

Everything is walked forward one game at a time, so every figure a game sees
is built from games already played -- including the table of what a starting
spot is worth.

**Result: not adopted.** Tested under a pre-registered plan
(`scripts/experiments/drive_model.py`, committed before it ran), then rerun
unchanged after a data fix (the drive scores below were wrong for about 47
drives a season; see `drive_table`):

    tuning 2012-2015                 spread   total
    current model                    10.554   10.753
    best drive variant, added        10.553   10.760   (rate 0.02, garbage dropped;
                                                          total: rate 0.02, garbage kept)
    best drive variant, replacing    10.628   10.775

The one variant that edged the current model on spread in tuning was run on
2016-2025 once and came out worse there (+0.001, z -0.4). On totals the
current model won the tuning window. Drive ratings alone trail Elo by about
0.07 points; added to it they carry nothing it and the quarterback ratings do
not already have. Kept so nobody rebuilds it on instinct; not used by any
projection. The drive table itself is used, by `projections.simulation`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DRIVE_COLUMNS = ["game_id", "season", "season_type", "fixed_drive", "posteam", "defteam",
                 "play_type", "yardline_100", "qtr", "score_differential",
                 "posteam_score", "posteam_score_post", "defteam_score", "defteam_score_post",
                 "qb_dropback"]
SCRIMMAGE = ("run", "pass", "punt", "field_goal", "qb_kneel", "qb_spike", "no_play")
CLOCK_ONLY = ("qb_kneel", "qb_spike")
# Starting spots are grouped ten yards at a time: fine enough to separate a
# drive from the 20 and one from midfield, coarse enough to fill every group.
SPOT_WIDTH = 10
# Garbage time, for the `competitive_only` variant.
GARBAGE_QUARTER = 4
GARBAGE_MARGIN = 16


def drive_table(pbp: pd.DataFrame) -> pd.DataFrame:
    """One row per drive: who had it, where it started, and what it was worth."""
    columns = ["game_id", "season", "drive", "offense", "defense", "start", "points",
               "competitive", "qtr", "score_differential", "dropbacks", "rushes"]
    if pbp.empty:
        return pd.DataFrame(columns=columns)
    plays = pbp[pbp["season_type"].isin(["REG", "POST"]) & pbp["fixed_drive"].notna()
                & pbp["posteam"].notna()]
    keys = ["game_id", "fixed_drive"]
    # Scores are read from the drive's own offense's side on every row. After a
    # return touchdown the try's row names the scoring defense as `posteam`,
    # and reading `posteam_score` there mixed the two teams' scores: 47 drives
    # a season came out worth -20 or +21 points.
    offense = plays.groupby(keys, sort=False)["posteam"].transform("first")
    same = plays["posteam"].eq(offense)
    plays = plays.assign(
        off_pre=np.where(same, plays["posteam_score"], plays["defteam_score"]),
        off_post=np.where(same, plays["posteam_score_post"], plays["defteam_score_post"]),
        def_pre=np.where(same, plays["defteam_score"], plays["posteam_score"]),
        def_post=np.where(same, plays["defteam_score_post"], plays["posteam_score_post"]))
    first = plays.groupby(keys, sort=False).first()
    last = plays.groupby(keys, sort=False).last()
    snaps = plays[plays["play_type"].isin(SCRIMMAGE)]
    opening = snaps.groupby(keys, sort=False).first()
    clock_only = (snaps.assign(clock=snaps["play_type"].isin(CLOCK_ONLY))
                  .groupby(keys, sort=False)["clock"].all())
    # Volume per drive, for the possession simulation's props figures: a
    # dropback is a pass play, a sack or a scramble; a rush is a designed run.
    volume = (snaps.assign(dropbacks=snaps["qb_dropback"].fillna(0).eq(1),
                           rushes=snaps["play_type"].eq("run") & ~snaps["qb_dropback"].fillna(0).eq(1))
              .groupby(keys, sort=False)[["dropbacks", "rushes"]].sum())
    out = pd.DataFrame({
        "season": first["season"],
        "offense": first["posteam"],
        "defense": first["defteam"],
        "points": ((last["off_post"] - first["off_pre"]) - (last["def_post"] - first["def_pre"])),
    })
    out = out.join(opening[["yardline_100", "qtr", "score_differential"]], how="inner")
    out = out.join(volume, how="left")
    out = out[out["points"].notna() & out["yardline_100"].notna()]
    garbage = ((out["qtr"] >= GARBAGE_QUARTER) & (out["score_differential"].abs() > GARBAGE_MARGIN))
    out["competitive"] = ~(garbage | clock_only.reindex(out.index).fillna(False).to_numpy())
    out = out.reset_index().rename(columns={"fixed_drive": "drive", "yardline_100": "start"})
    out["start"] = out["start"].astype(float)
    out["points"] = out["points"].astype(float)
    out[["dropbacks", "rushes"]] = out[["dropbacks", "rushes"]].fillna(0).astype(float)
    return out[columns]


@dataclass(frozen=True)
class DriveParams:
    rate: float = 0.01             # per drive
    carry: float = 0.70            # share of a rating that survives an offseason
    competitive_only: bool = False
    default_points: float = 2.0    # a drive's worth before any history


@dataclass
class DriveWalk:
    home_points: np.ndarray        # expected net points per home drive, before the game
    away_points: np.ndarray
    drives: np.ndarray             # expected drives per team
    margin: np.ndarray             # drives x (home - away)
    total: np.ndarray              # drives x (home + away)


class _SpotTable:
    """What a drive from each starting spot has been worth, as of now."""

    def __init__(self, default: float):
        self.sums = np.zeros(100 // SPOT_WIDTH + 1)
        self.counts = np.zeros_like(self.sums)
        self.default = default

    def value(self, start: np.ndarray) -> np.ndarray:
        bucket = (np.asarray(start, dtype=float) // SPOT_WIDTH).astype(int)
        total = self.counts.sum()
        overall = self.sums.sum() / total if total else self.default
        with np.errstate(invalid="ignore", divide="ignore"):
            means = np.where(self.counts > 0, self.sums / np.maximum(self.counts, 1), overall)
        return means[bucket]

    def average(self) -> float:
        total = self.counts.sum()
        return self.sums.sum() / total if total else self.default

    def add(self, start: np.ndarray, points: np.ndarray) -> None:
        bucket = (np.asarray(start, dtype=float) // SPOT_WIDTH).astype(int)
        np.add.at(self.sums, bucket, points)
        np.add.at(self.counts, bucket, 1)


def walk(games: pd.DataFrame, drives: pd.DataFrame, params: DriveParams = DriveParams()) -> DriveWalk:
    n = len(games)
    home, away = games["home_team"].to_numpy(), games["away_team"].to_numpy()
    season = games["season"].to_numpy()
    finished = games["finished"].to_numpy(dtype=bool)
    by_game = {gid: rows for gid, rows in drives.groupby("game_id", sort=False)}

    spots = _SpotTable(params.default_points)
    offense: dict[str, float] = {}
    defense: dict[str, float] = {}
    field: dict[str, float] = {}     # own drives' starting value above average
    last_season: dict[str, int] = {}
    drive_counts: list[float] = []   # drives per team per game, as played

    out = {k: np.zeros(n) for k in ("home_points", "away_points", "drives")}
    for i in range(n):
        year = int(season[i])
        for team in (home[i], away[i]):
            if team in last_season and last_season[team] != year:
                for table in (offense, defense, field):
                    table[team] = table.get(team, 0.0) * params.carry
            last_season[team] = year
        league = spots.average()
        out["home_points"][i] = (league + offense.get(home[i], 0.0) + defense.get(away[i], 0.0)
                                 + field.get(home[i], 0.0))
        out["away_points"][i] = (league + offense.get(away[i], 0.0) + defense.get(home[i], 0.0)
                                 + field.get(away[i], 0.0))
        recent = drive_counts[-512:]
        out["drives"][i] = float(np.mean(recent)) if recent else 11.0
        if not finished[i]:
            continue
        rows = by_game.get(games["game_id"].iat[i])
        if rows is None or rows.empty:
            continue
        start = rows["start"].to_numpy(dtype=float)
        points = rows["points"].to_numpy(dtype=float)
        expected_spot = spots.value(start)
        rated = rows["competitive"].to_numpy(dtype=bool) if params.competitive_only \
            else np.ones(len(rows), dtype=bool)
        for o, d, spot, pts, use in zip(rows["offense"], rows["defense"], expected_spot,
                                        points, rated):
            if not use:
                continue
            error = pts - spot - offense.get(o, 0.0) - defense.get(d, 0.0)
            offense[o] = offense.get(o, 0.0) + params.rate * error
            defense[d] = defense.get(d, 0.0) + params.rate * error
            field[o] = field.get(o, 0.0) + params.rate * ((spot - league) - field.get(o, 0.0))
        drive_counts.append(len(rows) / 2)
        spots.add(start, points)

    margin = out["drives"] * (out["home_points"] - out["away_points"])
    total = out["drives"] * (out["home_points"] + out["away_points"])
    return DriveWalk(home_points=out["home_points"], away_points=out["away_points"],
                     drives=out["drives"], margin=margin, total=total)


def cached_drives(corpus, seasons: list[int], cache_dir) -> pd.DataFrame:
    """Drive rows per season, rebuilt when the source file or this code changes."""
    import json
    from pathlib import Path

    from browns_report.projections.cache import cache_key, stamp_matches

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for season in seasons:
        if not corpus.path("pbp", season).exists():
            continue
        manifest = corpus.manifest("pbp", season)
        target = cache_dir / f"drives_{season}.parquet"
        stamp = cache_dir / f"drives_{season}.json"
        key = {"sha256": manifest["sha256"], "columns": cache_key(DRIVE_COLUMNS, drive_table)}
        if target.exists() and stamp.exists() and stamp_matches(stamp, key):
            corpus.used[f"pbp/{season}"] = manifest
            frames.append(pd.read_parquet(target))
            continue
        rows = drive_table(corpus.read("pbp", season, columns=DRIVE_COLUMNS, refresh=False))
        rows.to_parquet(target, index=False)
        stamp.write_text(json.dumps({"season": season, **key}))
        frames.append(rows)
    if not frames:
        return drive_table(pd.DataFrame(columns=DRIVE_COLUMNS))
    return pd.concat(frames, ignore_index=True)
