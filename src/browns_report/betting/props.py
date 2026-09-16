"""Player props: our probability against the posted price, logged so it can be
graded.

No free source has prop-line history, so the only way to learn whether the
player model beats these markets is to record the lines from now on and grade
them. Until enough are graded, every prop is **unmeasured** and nothing is
staked -- the page shows the comparison and says how far the record has to go.

The distinctions this module keeps:

* **Fair versus break-even.** A two-sided prop (over/under) can have its margin
  removed, giving the book's actual belief; that is what our probability is
  scored against. The break-even (vig included) is what a bet would have to
  clear, and is shown beside it. An anytime touchdown is usually priced on the
  "yes" side only, so it has a break-even and no fair probability.
* **One book.** Prices from several books are not averaged -- an average of
  prices nobody posted is not a price. The first book in `PREFERRED_BOOKS`
  that priced a player's market is used, and named -- one line per player and
  market, so a game is never counted twice.
* **One snapshot per game graded.** A game's last snapshot before kickoff is
  the one graded, so a line seen in four windows counts once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from browns_report.betting import prices
from browns_report.metrics.injuries import match_key

PREFERRED_BOOKS = ("draftkings", "fanduel", "betmgm", "williamhill_us", "betrivers")
# Graded lines a market needs before its record is read as evidence.
MIN_GRADED = 300
STAT = {"passing_yards": "passing_yards", "rushing_yards": "rushing_yards",
        "receiving_yards": "receiving_yards", "receptions": "receptions"}
MARKET_LABELS = {"passing_yards": "Passing yards", "rushing_yards": "Rushing yards",
                 "receiving_yards": "Receiving yards", "receptions": "Receptions",
                 "touchdown": "Anytime touchdown"}

LEDGER_COLUMNS = ["game_id", "window", "captured_at", "gsis_id", "player", "team", "market",
                  "line", "book", "over_american", "under_american", "p_model", "p_fair",
                  "break_even_over", "break_even_under"]


def _decimal(american) -> float | None:
    return None if american is None or pd.isna(american) else prices.american_to_decimal(american)


def _book_order(book: str) -> int:
    return PREFERRED_BOOKS.index(book) if book in PREFERRED_BOOKS else len(PREFERRED_BOOKS)


def _main_line(group: pd.DataFrame, market: str):
    """The book and line to use for one player's market.

    One line per player and market, never one per posted line: two books at
    205.5 and 210.5 are the same question, and logging both would count one
    game twice in the graded record. The most-preferred book that priced the
    market is used; if it posts alternates, its main line -- the one whose two
    sides are priced most evenly -- is kept.
    """
    for book in sorted(group["book"].unique(), key=lambda b: (_book_order(b), b)):
        quotes = group[group["book"] == book]
        best, best_gap = None, None
        for line, at_line in quotes.groupby("line", dropna=False):
            side = {row.side: row.american for row in at_line.itertuples()}
            if market == "touchdown":
                if "yes" in side:
                    return book, line, side
                continue
            if "over" not in side:
                continue
            over_d, under_d = _decimal(side.get("over")), _decimal(side.get("under"))
            gap = abs(1 / over_d - 1 / under_d) if over_d and under_d else 1.0
            if best_gap is None or gap < best_gap:
                best, best_gap = (book, line, side), gap
        if best is not None:
            return best
    return None


def price_table(snapshot: pd.DataFrame, projections) -> pd.DataFrame:
    """One row per projected player and market, from one named book.

    `p_model` is the chance of the over (or of scoring, for a touchdown).
    Players the projections do not cover are dropped here, not guessed at.
    """
    if snapshot is None or snapshot.empty or not projections:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    by_name = {match_key(p.player): p for p in projections}
    rows = []
    frame = snapshot.assign(key=snapshot["player"].map(match_key))
    for (key, market), group in frame.groupby(["key", "market"]):
        player = by_name.get(key)
        if player is None:
            continue
        picked = _main_line(group, market)
        if picked is None:
            continue
        book, line, side = picked
        chosen = group[group["book"] == book]
        if market == "touchdown":
            if player.touchdown is None or "yes" not in side:
                continue
            over, under, p_model = side["yes"], side.get("no"), player.touchdown
        else:
            projected = player.markets.get(market)
            if projected is None or "over" not in side or pd.isna(line):
                continue
            over, under = side["over"], side.get("under")
            p_model = projected.over_probability(float(line))
        over_d, under_d = _decimal(over), _decimal(under)
        fair = (prices.fair_probabilities([over_d, under_d], "multiplicative")
                if over_d and under_d else None)
        first = chosen.iloc[0]
        rows.append({
            "game_id": first["game_id"], "window": first["window"],
            "captured_at": first["captured_at"], "gsis_id": player.gsis_id,
            "player": player.player, "team": player.team, "market": market,
            "line": None if pd.isna(line) else float(line), "book": book,
            "over_american": over, "under_american": under, "p_model": float(p_model),
            "p_fair": None if fair is None else float(fair[0]),
            "break_even_over": prices.break_even_probability(over_d) if over_d else None,
            "break_even_under": prices.break_even_probability(under_d) if under_d else None,
        })
    return pd.DataFrame(rows, columns=LEDGER_COLUMNS)


def path_for(data_dir: Path) -> Path:
    return Path(data_dir) / "odds" / "prop_ledger.parquet"


def load(data_dir: Path) -> pd.DataFrame:
    target = path_for(data_dir)
    if not target.is_file():
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    frame = pd.read_parquet(target)
    frame["captured_at"] = pd.to_datetime(frame["captured_at"], utc=True)
    return frame


def record(data_dir: Path, table: pd.DataFrame) -> int:
    """Append priced rows for snapshots not already logged; the first write wins."""
    if table is None or table.empty:
        return 0
    existing = load(data_dir)
    key = ["game_id", "captured_at", "gsis_id", "market", "line"]
    fresh = table.copy()
    fresh["captured_at"] = pd.to_datetime(fresh["captured_at"], utc=True)
    if len(existing):
        seen = set(map(tuple, existing[key].astype(str).to_numpy()))
        fresh = fresh[[tuple(r) not in seen for r in fresh[key].astype(str).to_numpy()]]
    if fresh.empty:
        return 0
    combined = pd.concat([existing, fresh], ignore_index=True) if len(existing) else fresh
    target = path_for(data_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".partial")
    combined.to_parquet(tmp, index=False)
    tmp.replace(target)
    return len(fresh)


def grade(ledger: pd.DataFrame, player_rows: pd.DataFrame) -> pd.DataFrame:
    """Each game's last logged snapshot, joined to what the player did.

    `player_rows` are finished player-games (one row per player who took an
    offensive snap). A player with no row did not play, and his props are void:
    dropped, as a book would refund them.
    """
    if ledger.empty or player_rows is None or player_rows.empty:
        return ledger.iloc[0:0].assign(outcome=[], won_over=[])
    last = ledger.groupby("game_id")["captured_at"].transform("max")
    graded = ledger[ledger["captured_at"] == last]
    played = player_rows.set_index(["game_id", "gsis_id"])
    outcomes, keep = [], []
    for row in graded.itertuples():
        key = (row.game_id, row.gsis_id)
        if key not in played.index:
            keep.append(False)
            outcomes.append(np.nan)
            continue
        box = played.loc[key]
        box = box.iloc[0] if isinstance(box, pd.DataFrame) else box
        if row.market == "touchdown":
            value = float(box["receiving_tds"] + box["rushing_tds"])
        else:
            value = float(box[STAT[row.market]])
        keep.append(True)
        outcomes.append(value)
    out = graded.assign(outcome=outcomes)[keep].copy()
    threshold = np.where(out["market"] == "touchdown", 0.5, out["line"].astype(float))
    out["won_over"] = (out["outcome"].to_numpy(dtype=float) > threshold).astype(float)
    # A whole-number line landed on exactly is a push: neither side is graded.
    push = (out["market"] != "touchdown") & (out["outcome"] == out["line"])
    return out[~push].reset_index(drop=True)


@dataclass(frozen=True)
class PropRecord:
    market: str
    label: str
    graded: int
    model_log_loss: float | None
    market_log_loss: float | None     # of the book's fair probability; two-sided lines only
    model_side_hits: int
    flat_return: float | None         # per unit, taking the model's side at the posted price

    @property
    def measured(self) -> bool:
        return self.graded >= MIN_GRADED

    @property
    def needed(self) -> int:
        return max(MIN_GRADED - self.graded, 0)


def _log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def measure(graded: pd.DataFrame) -> list[PropRecord]:
    records = []
    for market in MARKET_LABELS:
        rows = graded[graded["market"] == market] if len(graded) else graded
        if rows is None or rows.empty:
            records.append(PropRecord(market, MARKET_LABELS[market], 0, None, None, 0, None))
            continue
        y = rows["won_over"].to_numpy(dtype=float)
        p = rows["p_model"].to_numpy(dtype=float)
        fair = rows["p_fair"].astype(float).to_numpy()
        two_sided = ~np.isnan(fair)
        # The model's side: over when it clears the over's break-even, under
        # when the under's; otherwise no position, and nothing to return.
        be_over = rows["break_even_over"].astype(float).to_numpy()
        be_under = rows["break_even_under"].astype(float).to_numpy()
        over_d = rows["over_american"].map(_decimal).astype(float).to_numpy()
        under_d = rows["under_american"].map(_decimal).astype(float).to_numpy()
        take_over = p > be_over
        take_under = (1 - p) > be_under
        returns = np.where(take_over, np.where(y == 1, over_d - 1, -1.0),
                           np.where(take_under, np.where(y == 0, under_d - 1, -1.0), np.nan))
        taken = ~np.isnan(returns)
        hits = int(np.sum((take_over & (y == 1)) | (~take_over & take_under & (y == 0))))
        records.append(PropRecord(
            market=market, label=MARKET_LABELS[market], graded=int(len(rows)),
            model_log_loss=_log_loss(p, y),
            market_log_loss=_log_loss(fair[two_sided], y[two_sided]) if two_sided.any() else None,
            model_side_hits=hits,
            flat_return=float(np.nanmean(returns)) if taken.any() else None,
        ))
    return records
