"""Where prop prices and the pull log live, and how a build reads them back.

Two parquet files under `data/odds/`:

* `pulls.parquet` -- every paid request: when, for which game and window, what
  it cost, what was left, and the sha256 of the archived body. The budget reads
  this, so it is written before anything else is done with the response.
* `props.parquet` -- one row per price per snapshot.

A build reads the latest snapshot taken *at or before its cutoff*, never a
later one, so rebuilding last week's report shows last week's prices.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

PULL_COLUMNS = ["game_id", "window", "pulled_at", "event_id", "credits_last",
                "credits_remaining", "credits_used", "url", "sha256", "byte_count"]
QUOTE_COLUMNS = ["game_id", "window", "captured_at", "book", "market", "player", "side",
                 "line", "american", "book_updated"]


def _dir(data_dir: Path) -> Path:
    return Path(data_dir) / "odds"


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=columns)
    frame = pd.read_parquet(path)
    for column in columns:
        if column not in frame.columns:
            frame[column] = None
    return frame[columns]


def _write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def pulls(data_dir: Path) -> pd.DataFrame:
    frame = _read(_dir(data_dir) / "pulls.parquet", PULL_COLUMNS)
    if len(frame):
        frame["pulled_at"] = pd.to_datetime(frame["pulled_at"], utc=True)
    return frame


def pull_records(data_dir: Path) -> list[dict]:
    frame = pulls(data_dir)
    return [{**row, "pulled_at": row["pulled_at"].to_pydatetime()}
            for row in frame.to_dict("records")]


def record_pull(data_dir: Path, row: dict) -> None:
    frame = pd.concat([pulls(data_dir), pd.DataFrame([row], columns=PULL_COLUMNS)],
                      ignore_index=True)
    _write(frame, _dir(data_dir) / "pulls.parquet")


def quotes(data_dir: Path) -> pd.DataFrame:
    frame = _read(_dir(data_dir) / "props.parquet", QUOTE_COLUMNS)
    if len(frame):
        frame["captured_at"] = pd.to_datetime(frame["captured_at"], utc=True)
    return frame


def record_quotes(data_dir: Path, rows: list[dict]) -> None:
    if not rows:
        return
    frame = pd.concat([quotes(data_dir), pd.DataFrame(rows, columns=QUOTE_COLUMNS)],
                      ignore_index=True)
    _write(frame, _dir(data_dir) / "props.parquet")


def latest_snapshot(data_dir: Path, game_id: str, *, as_of: datetime) -> pd.DataFrame:
    """The last snapshot for a game captured at or before `as_of`."""
    frame = quotes(data_dir)
    if not len(frame):
        return frame
    frame = frame[(frame["game_id"] == game_id) & (frame["captured_at"] <= pd.Timestamp(as_of))]
    if not len(frame):
        return frame
    last = frame["captured_at"].max()
    return frame[frame["captured_at"] == last].reset_index(drop=True)


def snapshots_for(data_dir: Path, game_id: str) -> pd.DataFrame:
    frame = quotes(data_dir)
    return frame[frame["game_id"] == game_id].reset_index(drop=True) if len(frame) else frame
