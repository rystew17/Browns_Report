"""Results: records, point differential and the Pythagorean luck gap.

**Pythagorean record.** Expected win share from points scored and allowed,

    PF^x / (PF^x + PA^x),  x = 2.37

the exponent commonly used for the NFL (Football Outsiders' fit). Expected
wins are that share times games played; **luck** is actual wins minus
expected. A tie counts half a win on both sides.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

PYTHAGOREAN_EXPONENT = 2.37


def pythagorean_share(points_for: float, points_against: float,
                      exponent: float = PYTHAGOREAN_EXPONENT) -> float | None:
    """>>> round(pythagorean_share(300, 200), 4)
    0.7233
    """
    if points_for <= 0 and points_against <= 0:
        return None
    pf, pa = points_for ** exponent, points_against ** exponent
    return pf / (pf + pa)


def team_games(finished_games: pd.DataFrame) -> pd.DataFrame:
    """One row per team per finished game, in kickoff order."""
    g = finished_games
    home = pd.DataFrame({
        "game_id": g["game_id"], "season": g["season"], "week": g["week"],
        "game_type": g["game_type"], "kickoff_utc": g["kickoff_utc"],
        "team": g["home_team"], "opponent": g["away_team"], "is_home": True,
        "points_for": g["home_score"], "points_against": g["away_score"]})
    away = pd.DataFrame({
        "game_id": g["game_id"], "season": g["season"], "week": g["week"],
        "game_type": g["game_type"], "kickoff_utc": g["kickoff_utc"],
        "team": g["away_team"], "opponent": g["home_team"], "is_home": False,
        "points_for": g["away_score"], "points_against": g["home_score"]})
    games = pd.concat([home, away], ignore_index=True)
    games["win_value"] = (games["points_for"] > games["points_against"]).astype(float)
    games.loc[games["points_for"] == games["points_against"], "win_value"] = 0.5
    return games.sort_values(["kickoff_utc", "game_id", "is_home"]).reset_index(drop=True)


@dataclass(frozen=True)
class Record:
    games: int
    wins: int
    losses: int
    ties: int
    points_for: int
    points_against: int
    pythagorean_share: float | None

    @property
    def point_differential(self) -> int:
        return self.points_for - self.points_against

    @property
    def expected_wins(self) -> float | None:
        share = self.pythagorean_share
        return None if share is None else share * self.games

    @property
    def luck(self) -> float | None:
        expected = self.expected_wins
        return None if expected is None else self.wins + 0.5 * self.ties - expected

    @property
    def label(self) -> str:
        return f"{self.wins}-{self.losses}" + (f"-{self.ties}" if self.ties else "")


def record(games: pd.DataFrame) -> Record:
    """A record from one team's rows of `team_games`."""
    pf = int(games["points_for"].sum())
    pa = int(games["points_against"].sum())
    return Record(
        games=len(games),
        wins=int((games["win_value"] == 1).sum()),
        losses=int((games["win_value"] == 0).sum()),
        ties=int((games["win_value"] == 0.5).sum()),
        points_for=pf, points_against=pa,
        pythagorean_share=pythagorean_share(pf, pa) if len(games) else None,
    )
