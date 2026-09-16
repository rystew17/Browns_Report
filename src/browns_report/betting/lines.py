"""Game lines: what the model said against the line of the moment, and where
the line closed.

Profit cannot settle whether a model has an edge on any horizon anyone waits
for; closing line value can, in a few hundred games. The question it asks is
cheap: after the model disagreed with a line, did the market move toward the
model? It needs no bet and no outcome, only the close.

Every row comes from nflverse's schedule file, which carries spreads, totals
and prices for free, so the ledger covers the whole league slate each week
rather than the Browns alone -- seventeen games a season would never reach a
readable sample; the league reaches one inside a season.

Rules that keep the record honest:

* A row is written only by a live build, for games not yet kicked off, and it
  carries the time its line was *observed* (the schedule file's fetch time),
  not the time the build ran.
* One row per game per build window, and the first one written is kept: a
  later rebuild can never revise what the model said.
* A game is scored once, from its earliest row -- the midweek number, which
  had the most time to be proved right or wrong -- so a game logged in four
  windows does not count four times.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from browns_report.odds import budget

COLUMNS = ["game_id", "season", "week", "home_team", "away_team", "window", "observed_at",
           "projected_margin", "projected_total", "spread_line", "total_line",
           "home_spread_odds", "away_spread_odds", "over_odds", "under_odds",
           "home_moneyline", "away_moneyline"]
# Where closing line value starts to separate from noise.
ENOUGH_GAMES = 200


def path_for(data_dir: Path) -> Path:
    return Path(data_dir) / "odds" / "game_lines.parquet"


def load(data_dir: Path) -> pd.DataFrame:
    target = path_for(data_dir)
    if not target.is_file():
        return pd.DataFrame(columns=COLUMNS)
    frame = pd.read_parquet(target)
    frame["observed_at"] = pd.to_datetime(frame["observed_at"], utc=True)
    return frame


def slate_rows(slate: pd.DataFrame, games: pd.DataFrame, *,
               observed_at: datetime) -> list[dict]:
    """Rows for every slate game that had a line and had not kicked off."""
    prices = games.set_index("game_id")
    rows = []
    for game in slate.itertuples():
        if game.game_id not in prices.index:
            continue
        line = prices.loc[game.game_id]
        kickoff = game.kickoff_utc
        if pd.isna(line.get("spread_line")) or kickoff is None or pd.isna(kickoff):
            continue
        window = budget.window_for(observed_at, pd.Timestamp(kickoff).to_pydatetime())
        if window is None:
            continue
        rows.append({
            "game_id": game.game_id, "season": int(game.season), "week": int(game.week),
            "home_team": game.home_team, "away_team": game.away_team, "window": window,
            "observed_at": observed_at,
            "projected_margin": float(game.projected_margin),
            "projected_total": float(game.projected_total),
            **{column: (None if pd.isna(line.get(column)) else float(line.get(column)))
               for column in COLUMNS[9:]},
        })
    return rows


def record(data_dir: Path, rows: list[dict]) -> int:
    """Append new (game, window) rows; returns how many were new."""
    if not rows:
        return 0
    existing = load(data_dir)
    fresh = pd.DataFrame(rows, columns=COLUMNS)
    fresh["observed_at"] = pd.to_datetime(fresh["observed_at"], utc=True)
    seen = set(zip(existing["game_id"], existing["window"]))
    fresh = fresh[[(g, w) not in seen for g, w in zip(fresh["game_id"], fresh["window"])]]
    if fresh.empty:
        return 0
    combined = pd.concat([existing, fresh], ignore_index=True) if len(existing) else fresh
    target = path_for(data_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".partial")
    combined.to_parquet(tmp, index=False)
    tmp.replace(target)
    return len(fresh)


@dataclass(frozen=True)
class LineRecord:
    """The running scoreboard for one kind of line (spread or total)."""
    kind: str
    games: int
    toward: int          # the line moved toward the model
    away: int            # the line moved away
    flat: int            # the line did not move, or the model agreed with it
    mean_points: float   # average movement in the model's direction, points
    side_games: int      # games decided against the close, pushes removed
    side_wins: int       # the model's side of the close won

    @property
    def enough(self) -> bool:
        return self.games >= ENOUGH_GAMES

    @property
    def toward_rate(self) -> float | None:
        moved = self.toward + self.away
        return self.toward / moved if moved else None

    @property
    def side_rate(self) -> float | None:
        return self.side_wins / self.side_games if self.side_games else None


def scored(ledger: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Each finished game's earliest row, joined to its closing lines and result."""
    if ledger.empty:
        return ledger.assign(close_spread=[], close_total=[], result=[], total=[])
    first = (ledger.sort_values(["game_id", "observed_at"], kind="mergesort")
             .drop_duplicates("game_id", keep="first"))
    finals = games[games["finished"]][["game_id", "spread_line", "total_line", "result", "total"]]
    finals = finals.rename(columns={"spread_line": "close_spread", "total_line": "close_total"})
    return first.merge(finals, on="game_id", how="inner").reset_index(drop=True)


def _summary(kind, model, line, close, outcome) -> LineRecord:
    gap = model - line
    move = close - line
    direction = np.sign(gap)
    toward = int(np.sum((move * direction) > 0))
    away = int(np.sum((move * direction) < 0))
    flat = int(len(gap) - toward - away)
    decided = outcome != close
    side_wins = int(np.sum(decided & (np.sign(outcome - close) == direction) & (direction != 0)))
    side_games = int(np.sum(decided & (direction != 0)))
    return LineRecord(kind=kind, games=int(len(gap)), toward=toward, away=away, flat=flat,
                      mean_points=float(np.mean(move * direction)) if len(gap) else 0.0,
                      side_games=side_games, side_wins=side_wins)


def measure(ledger: pd.DataFrame, games: pd.DataFrame) -> tuple[LineRecord, LineRecord]:
    rows = scored(ledger, games)
    num = lambda c: rows[c].to_numpy(dtype=float) if len(rows) else np.array([])  # noqa: E731
    spread = _summary("spread", num("projected_margin"), num("spread_line"),
                      num("close_spread"), num("result"))
    has_total = ~np.isnan(num("total_line")) if len(rows) else np.array([], dtype=bool)
    total = _summary("total", num("projected_total")[has_total], num("total_line")[has_total],
                     num("close_total")[has_total], num("total")[has_total])
    return spread, total
