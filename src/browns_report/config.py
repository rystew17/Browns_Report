"""Configuration and constants.

Anything that is a real-world fact (team ids, hosts, game types) is a constant
here. Anything environment-specific (GCP project, paths) comes from .env so the
repo stays shareable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(REPO_ROOT / ".env")

# ---------------------------------------------------------------------------
# Football constants
# ---------------------------------------------------------------------------

# Cleveland is "CLE" in nflverse and ESPN alike, and 5 in ESPN's team ids.
TEAM_ABBR = "CLE"
ESPN_TEAM_ID = 5

# The season in progress. An NFL season is named for the year it starts in,
# so a January playoff game belongs to the previous calendar year's season.
CURRENT_SEASON = 2026

# Game types that count. Preseason is excluded everywhere: pbp, schedules and
# snap counts all carry it, and counting it is the football version of the
# spring-training leak that once invented two meetings between clubs that had
# never played. nflverse spells these differently in different tables --
# schedules use game_type (REG, WC, DIV, CON, SB), pbp uses season_type
# (REG, POST) -- so both vocabularies are listed.
REGULAR_SEASON = "REG"
POSTSEASON_GAME_TYPES = ("WC", "DIV", "CON", "SB")
COMPETITIVE_GAME_TYPES = (REGULAR_SEASON, *POSTSEASON_GAME_TYPES)
COMPETITIVE_SEASON_TYPES = ("REG", "POST")

# Recent-form windows, in games played (not weeks, so a bye never empties one).
FORM_WINDOWS = (3, 5)

# ---------------------------------------------------------------------------
# Hosts
# ---------------------------------------------------------------------------

# nflverse release assets. Each dataset is a release tag; files inside are
# named by season. GitHub redirects the download to its object store.
NFLVERSE_RELEASES = "https://github.com/nflverse/nflverse-data/releases/download"
# The schedule with closing lines lives in a separate repository.
NFLVERSE_GAMES_CSV = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"

ESPN_CORE_BASE = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl"
# site.api.espn.com serves the same paths, but its CDN blocks some clients: on
# 2026-09-14 curl got a 403 there while Python requests got a 200. site.web
# answered both, so it is the host we depend on.
ESPN_SITE_BASE = "https://site.web.api.espn.com/apis/site/v2/sports/football/nfl"

NFL_INJURIES_URL = "https://www.nfl.com/injuries/"
NWS_BASE = "https://api.weather.gov"

# ---------------------------------------------------------------------------
# Politeness
# ---------------------------------------------------------------------------
# None of these hosts publishes a limit for this kind of use. We stay well
# under anything that could look like abuse: the project depends on continued
# access to somebody else's servers.

REQUESTS_PER_SECOND = 4.0

# Per-host overrides. NFL.com is fetched a handful of times a day and gains
# nothing from speed; the weather service asks clients to be gentle.
REQUESTS_PER_SECOND_BY_HOST = {
    "www.nfl.com": 0.5,
    "api.weather.gov": 1.0,
}

REQUEST_TIMEOUT_SECONDS = 60
MAX_RETRIES = 4
# NWS rejects requests without an identifying User-Agent.
USER_AGENT = (
    "browns-report/0.1 (personal game preview; contact via repo owner)"
)


@dataclass(frozen=True)
class Settings:
    gcp_project: str
    bq_dataset: str
    bq_location: str
    bq_max_bytes_billed: int
    raw_archive_dir: Path
    output_dir: Path
    # Corpora, snapshots and fitted models. Local in development; a mounted
    # bucket on Cloud Run, where the container filesystem does not survive.
    data_dir: Path = Path("data")
    access_token: str = ""
    gcs_bucket: str = ""

    @property
    def dataset_ref(self) -> str:
        return f"{self.gcp_project}.{self.bq_dataset}"

    def table(self, name: str) -> str:
        return f"{self.dataset_ref}.{name}"


def load_settings() -> Settings:
    raw_archive = Path(os.environ.get("RAW_ARCHIVE_DIR", "data/raw"))
    if not raw_archive.is_absolute():
        raw_archive = REPO_ROOT / raw_archive

    data_dir = (Path(os.environ["DATA_DIR"]) if os.environ.get("DATA_DIR")
                else raw_archive.parent)
    output_dir = (Path(os.environ["OUTPUT_DIR"]) if os.environ.get("OUTPUT_DIR")
                  else REPO_ROOT / "out")

    return Settings(
        # Optional until BigQuery is in use: a report builds without it.
        gcp_project=os.environ.get("GCP_PROJECT", "").strip(),
        bq_dataset=os.environ.get("BQ_DATASET", "browns_report"),
        bq_location=os.environ.get("BQ_LOCATION", "US"),
        bq_max_bytes_billed=int(
            os.environ.get("BQ_MAX_BYTES_BILLED", str(1024**3))),
        raw_archive_dir=raw_archive,
        output_dir=output_dir,
        data_dir=data_dir,
        access_token=os.environ.get("ACCESS_TOKEN", "").strip(),
        gcs_bucket=os.environ.get("GCS_BUCKET", ""),
    )
