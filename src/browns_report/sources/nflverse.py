"""Client for nflverse release files (github.com/nflverse/nflverse-data).

nflverse is the backbone of the report: play-by-play with EPA and completion
probability, published team and player totals, snap counts, daily depth-chart
snapshots, the official injury report, Next Gen Stats, PFR advanced stats, FTN
charting and the id crosswalk that joins every other source.

Each dataset is a GitHub release tag, and each file inside is named by season.
We read the parquet files through `sources.http.fetch` rather than through
nflreadpy, so every file is rate limited, retried and archived by sha256 like
any other payload.

This module only fetches and decodes. It does no arithmetic.

Facts about the files, measured 2026-09-14:

* Snap counts and PFR advanced stats originate at Pro-Football-Reference. We
  read nflverse's redistribution and never PFR itself.
* `depth_charts` changed source after 2024: from 2025 on it is a set of daily
  snapshots keyed by `dt`, with no week column.
* `injuries` carries one practice status per player-week (the last one), so
  the Wednesday-to-Friday progression has to come from our own NFL.com
  snapshots.
* `ftn_charting` is posted with a lag; early in a season the current year's
  file does not exist yet, and that is not an error in the data.
* `pbp_participation` (coverage type, personnel) is published only after the
  season ends.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from browns_report.config import NFLVERSE_GAMES_CSV, NFLVERSE_RELEASES
from browns_report.sources.http import Archiver, FetchResult, download, fetch

SOURCE = "nflverse"

# Parquet files are large; a full season of play-by-play is tens of megabytes.
DOWNLOAD_TIMEOUT_SECONDS = 300


@dataclass(frozen=True)
class Dataset:
    tag: str
    filename: str  # may contain {season}

    @property
    def seasonal(self) -> bool:
        return "{season}" in self.filename


DATASETS: dict[str, Dataset] = {
    "pbp": Dataset("pbp", "play_by_play_{season}.parquet"),
    "schedules": Dataset("schedules", "games.parquet"),
    "player_stats_week": Dataset("stats_player", "stats_player_week_{season}.parquet"),
    "team_stats_week": Dataset("stats_team", "stats_team_week_{season}.parquet"),
    "snap_counts": Dataset("snap_counts", "snap_counts_{season}.parquet"),
    "depth_charts": Dataset("depth_charts", "depth_charts_{season}.parquet"),
    "injuries": Dataset("injuries", "injuries_{season}.parquet"),
    "ngs_passing": Dataset("nextgen_stats", "ngs_passing.parquet"),
    "ngs_receiving": Dataset("nextgen_stats", "ngs_receiving.parquet"),
    "ngs_rushing": Dataset("nextgen_stats", "ngs_rushing.parquet"),
    "pfr_pass": Dataset("pfr_advstats", "advstats_week_pass_{season}.parquet"),
    "pfr_rush": Dataset("pfr_advstats", "advstats_week_rush_{season}.parquet"),
    "pfr_rec": Dataset("pfr_advstats", "advstats_week_rec_{season}.parquet"),
    "pfr_def": Dataset("pfr_advstats", "advstats_week_def_{season}.parquet"),
    "ftn_charting": Dataset("ftn_charting", "ftn_charting_{season}.parquet"),
    "participation": Dataset("pbp_participation", "pbp_participation_{season}.parquet"),
    "qbr_week": Dataset("espn_data", "qbr_week_level.parquet"),
    "players": Dataset("players", "players.parquet"),
    "rosters_weekly": Dataset("weekly_rosters", "roster_weekly_{season}.parquet"),
    "officials": Dataset("officials", "officials.parquet"),
    "teams": Dataset("teams", "teams_colors_logos.parquet"),
}


class DatasetNotPublished(LookupError):
    """The release has no file for this dataset and season (yet)."""


def url_for(name: str, season: int | None = None) -> str:
    dataset = DATASETS[name]
    if dataset.seasonal:
        if season is None:
            raise ValueError(f"{name} is published per season; pass season=")
        filename = dataset.filename.format(season=season)
    else:
        filename = dataset.filename
    return f"{NFLVERSE_RELEASES}/{dataset.tag}/{filename}"


def fetch_dataset(
    archiver: Archiver, name: str, *, season: int | None = None
) -> FetchResult:
    """Download one release file, archived with provenance.

    A 404 means the file has not been published, which early in a season is
    ordinary (FTN charting, participation) and must not be mistaken for an
    outage.
    """
    url = url_for(name, season)
    try:
        return fetch(url, source=SOURCE, archiver=archiver,
                     timeout=DOWNLOAD_TIMEOUT_SECONDS)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            raise DatasetNotPublished(f"{name} season={season}: {url}") from exc
        raise


def download_dataset(name: str, season: int | None, path: Path) -> FetchResult:
    """Download one release file to `path` for the corpus.

    Same 404 rule as `fetch_dataset`: an unpublished file is named, not
    raised as an outage.
    """
    url = url_for(name, season)
    try:
        return download(url, source=SOURCE, path=path,
                        timeout=DOWNLOAD_TIMEOUT_SECONDS)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            raise DatasetNotPublished(f"{name} season={season}: {url}") from exc
        raise


def fetch_games_csv(archiver: Archiver) -> FetchResult:
    """The schedule with closing spread, total and moneyline, back to 1999.

    Lives in the nfldata repository rather than the release assets, and is
    updated every few minutes.
    """
    return fetch(NFLVERSE_GAMES_CSV, source=SOURCE, archiver=archiver,
                 timeout=DOWNLOAD_TIMEOUT_SECONDS)


def read_parquet(result: FetchResult) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(result.content))


def read_csv(result: FetchResult) -> pd.DataFrame:
    # low_memory=False: games.csv mixes blank and numeric cells in the same
    # columns, and chunked type inference would split them across dtypes.
    return pd.read_csv(io.BytesIO(result.content), low_memory=False)


def load(archiver: Archiver, name: str, *, season: int | None = None) -> pd.DataFrame:
    """Fetch and decode in one step."""
    return read_parquet(fetch_dataset(archiver, name, season=season))
