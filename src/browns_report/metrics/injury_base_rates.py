"""How often a player with a given designation actually plays.

"Questionable" is the only game status that carries real information, and on
its own it tells a reader nothing: it has meant anything from a scratch to a
full workload. So the report answers it with measurement instead of adjective
-- the share of players with that designation who took a snap, from the
official injury reports joined to snap counts.

Measured over the seasons in the corpus (2023-2025 at the time of writing):

    Out                          0.0%   n = 3,467
    Doubtful                     0.7%   n =   452
    Questionable, DNP Friday    52.2%   n =   680
    Questionable, limited       67.3%   n = 2,561
    Questionable, full          70.6%   n = 1,059
    Not listed, DNP Friday      80.0%   n =   916

The join runs `gsis_id` (injuries) to `pfr_player_id` (snap counts) through
the nflverse player crosswalk, which matched 99.8% of snap rows.

A cell with too little support falls back to the status alone, and a status
never seen falls back to the overall rate; every answer carries the sample it
rests on so the page can print it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from browns_report.config import COMPETITIVE_GAME_TYPES
from browns_report.sources.injury_reports import normalize_game_status, normalize_practice

# Seasons of history used, counting back from the season before the report's.
DEFAULT_HISTORY_SEASONS = 3
# Below this many observations a (status, practice) cell is not trusted on its
# own and the status-only rate is used instead.
MIN_CELL = 50

NOT_LISTED = "Not listed"
ANY_PRACTICE = "Any"


@dataclass(frozen=True)
class PlayRate:
    probability: float
    sample: int
    basis: str      # "status and practice", "status", or "overall"

    @property
    def percent(self) -> float:
        return self.probability * 100


def seasons_for(season: int, count: int = DEFAULT_HISTORY_SEASONS) -> list[int]:
    return list(range(season - count, season))


def build_table(injuries: pd.DataFrame, snaps: pd.DataFrame,
                players: pd.DataFrame) -> pd.DataFrame:
    """One row per (status, practice) with the share who played and its size."""
    if injuries.empty or snaps.empty:
        return pd.DataFrame(columns=["status", "practice", "played", "n"])

    snaps = snaps[snaps["game_type"].isin(COMPETITIVE_GAME_TYPES)]
    crosswalk = players[["pfr_id", "gsis_id"]].dropna().drop_duplicates("pfr_id")
    with_ids = snaps.merge(crosswalk, left_on="pfr_player_id", right_on="pfr_id", how="left")
    played = (with_ids.groupby(["season", "week", "gsis_id"])
              [["offense_snaps", "defense_snaps", "st_snaps"]].sum().reset_index())

    rows = injuries.merge(played, on=["season", "week", "gsis_id"], how="left")
    rows = rows.assign(
        played=rows[["offense_snaps", "defense_snaps", "st_snaps"]].fillna(0).sum(axis=1) > 0,
        status=[normalize_game_status(s or "") or NOT_LISTED
                for s in rows["report_status"].fillna("")],
        practice=[normalize_practice(p or "") or ANY_PRACTICE
                  for p in rows["practice_status"].fillna("")],
    )
    table = (rows.groupby(["status", "practice"])["played"]
             .agg(played="mean", n="size").reset_index())
    return table.sort_values(["status", "practice"]).reset_index(drop=True)


def table_from_corpus(corpus, *, season: int,
                      history: int = DEFAULT_HISTORY_SEASONS) -> pd.DataFrame:
    seasons = seasons_for(season, history)
    injuries = corpus.read("injuries", seasons)
    snaps = corpus.read("snap_counts", seasons)
    players = corpus.read("players", columns=["gsis_id", "pfr_id"])
    return build_table(injuries, snaps, players)


def probability(table: pd.DataFrame, status: str | None,
                practice: str | None = None) -> PlayRate | None:
    """The measured play rate for a designation, with its fallbacks."""
    if table is None or table.empty:
        return None
    label = status or NOT_LISTED
    practice_label = practice or ANY_PRACTICE

    cell = table[(table["status"] == label) & (table["practice"] == practice_label)]
    if len(cell) and int(cell["n"].iloc[0]) >= MIN_CELL:
        return PlayRate(float(cell["played"].iloc[0]), int(cell["n"].iloc[0]),
                        "status and practice")

    by_status = table[table["status"] == label]
    if len(by_status) and by_status["n"].sum() > 0:
        weighted = (by_status["played"] * by_status["n"]).sum() / by_status["n"].sum()
        return PlayRate(float(weighted), int(by_status["n"].sum()), "status")

    total = table["n"].sum()
    if not total:
        return None
    overall = (table["played"] * table["n"]).sum() / total
    return PlayRate(float(overall), int(total), "overall")
