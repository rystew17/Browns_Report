"""Attach the betting page to a report build.

What a build does here depends on whether it is live:

* A **live** build may take a props snapshot (through every guardrail in
  `odds.budget`), and writes the week's slate to the game-line ledger and this
  game's priced props to the prop ledger.
* **Any** build -- live or a rebuild of an old report -- reads the latest
  snapshot captured at or before its cutoff and the ledgers as they stand, and
  judges each priced selection. A rebuild never spends a credit and never
  writes a ledger row.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from browns_report.betting import lines, prices, props, verdict
from browns_report.betting import record
from browns_report.odds import budget, capture, client, store
from browns_report.projections import engine


@dataclass
class BettingView:
    summary: str
    game_rows: list[dict]
    prop_rows: list[dict]
    prop_records: list[props.PropRecord]
    spread_record: lines.LineRecord
    total_record: lines.LineRecord
    price_records: list[record.PriceRecord]
    snapshot_window: str | None
    snapshot_at: datetime | None
    book_note: str
    credits: dict
    notes: list[str] = field(default_factory=list)
    disclaimer: str = verdict.DISCLAIMER
    coin: float = record.COIN


def _finite(value) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def _pair(p_model_a, p_model_b, american_a, american_b):
    """Model, fair and break-even for both sides of a two-way price."""
    dec_a, dec_b = prices.american_to_decimal(american_a), prices.american_to_decimal(american_b)
    fair = prices.fair_probabilities([dec_a, dec_b], "multiplicative") if dec_a and dec_b else None
    return [
        {"p_model": p_model_a, "p_fair": None if fair is None else fair[0],
         "break_even": prices.break_even_probability(dec_a) if dec_a else None,
         "american": american_a},
        {"p_model": p_model_b, "p_fair": None if fair is None else fair[1],
         "break_even": prices.break_even_probability(dec_b) if dec_b else None,
         "american": american_b},
    ]


def _points(value: float) -> str:
    return f"{value:+g}".replace("-", "−")


def game_rows(detail, row, live_spread) -> list[dict]:
    """Spread, total and moneyline for the report's game, both sides each."""
    game = detail.game
    home, away = game.home, game.away
    out = []
    line = _finite(row.get("spread_line"))
    home_odds, away_odds = _finite(row.get("home_spread_odds")), _finite(row.get("away_spread_odds"))
    if line is not None and detail.cover_probability is not None and home_odds and away_odds:
        home_cover = detail.cover_probability
        away_cover = 1 - home_cover - (detail.push_probability or 0.0)
        favored_home = home_cover >= away_cover
        for side, name, spread, is_home in zip(_pair(home_cover, away_cover, home_odds, away_odds),
                                               (home, away), (-line, line), (True, False)):
            side.update(market="Spread", selection=f"{name} {_points(spread)}",
                        verdict=verdict.spread(game.disagreement, break_even=side["break_even"],
                                               live=live_spread, p_model=side["p_model"],
                                               model_side=is_home == favored_home))
            out.append(side)
    total_line = _finite(row.get("total_line"))
    over_odds, under_odds = _finite(row.get("over_odds")), _finite(row.get("under_odds"))
    b = detail.backtest
    if total_line is not None and detail.over_probability is not None and over_odds and under_odds:
        evidence = (f"the closing total missed by {b.market_total_error:.2f} points a game "
                    f"against the model's {b.total_error:.2f}")
        # A whole-number total can land on the line, and a push is neither side.
        under = 1 - detail.over_probability - (detail.total_push_probability or 0.0)
        for side, name in zip(_pair(detail.over_probability, under, over_odds, under_odds),
                              (f"Over {total_line:g}", f"Under {total_line:g}")):
            side.update(market="Total", selection=name,
                        verdict=verdict.market_better(p_model=side["p_model"], p_fair=side["p_fair"],
                                                      break_even=side["break_even"],
                                                      evidence=evidence))
            out.append(side)
    home_ml, away_ml = _finite(row.get("home_moneyline")), _finite(row.get("away_moneyline"))
    if home_ml and away_ml and b.win_log_loss is not None:
        evidence = (f"the market's win probabilities scored a log-loss of "
                    f"{b.market_win_log_loss:.3f} against the model's {b.win_log_loss:.3f} "
                    f"(lower is better)")
        for side, name in zip(_pair(game.win_probability, 1 - game.win_probability,
                                    home_ml, away_ml), (home, away)):
            side.update(market="Moneyline", selection=name,
                        verdict=verdict.market_better(p_model=side["p_model"], p_fair=side["p_fair"],
                                                      break_even=side["break_even"],
                                                      evidence=evidence))
            out.append(side)
    for side in out:
        side["p_record"] = side["verdict"].p_record
    return out


def credits_panel(data_dir, game_id: str, now: datetime, remaining: int | None) -> dict:
    pulls = store.pull_records(data_dir)
    if remaining is None and pulls:
        remaining = pulls[-1].get("credits_remaining")
    return {
        "remaining": None if remaining is None or pd.isna(remaining) else int(remaining),
        "month_spent": budget.month_spend(pulls, now),
        "cap": budget.MONTHLY_CAP, "reserve": budget.RESERVE_CREDITS,
        "cost": client.PROP_PULL_COST,
        "windows": [p["window"] for p in pulls if p["game_id"] == game_id],
    }


def attach(settings, bundle, data, *, corpus, now: datetime | None = None,
           http=None) -> list[str]:
    detail = getattr(data, "projection_detail", None)
    games = getattr(data, "game_history", None)
    if detail is None or games is None:
        data.betting = None
        return ["no betting page: there is no projection to compare prices against"]
    now = now or datetime.now(timezone.utc)
    game = bundle.game
    notes, warnings = [], []

    remaining = None
    if bundle.live:
        kwargs = {"now": now}
        if http is not None:
            kwargs["http"] = http
        taken = capture.capture(settings, game, **kwargs)
        notes.append(f"Props: {taken.note}.")
        remaining = taken.remaining

    # A live build fixes its cutoff when it starts and takes its snapshot a
    # minute later, so reading "at or before the cutoff" skipped its own
    # snapshot: the first cloud build paid 5 credits for 229 prices and showed
    # none. Live, the read runs to now (still before kickoff, or nothing was
    # taken); a rebuild of an old report still stops at its cutoff.
    read_until = now if bundle.live else bundle.as_of
    snapshot = store.latest_snapshot(settings.data_dir, game.game_id, as_of=read_until)
    table = props.price_table(snapshot, getattr(data, "player_projections", []))

    if bundle.live:
        props.record(settings.data_dir, table)
        observed = datetime.fromisoformat(corpus.manifest("schedules")["fetched_at"])
        slate = engine.slate(games, detail.frame, season=game.season, week=game.week)
        logged = lines.record(settings.data_dir, lines.slate_rows(slate, games, observed_at=observed))
        notes.append(f"Game lines: {logged} new ledger rows from week {game.week}'s slate.")

    spread_record, total_record = lines.measure(lines.load(settings.data_dir), games)
    graded = props.grade(props.load(settings.data_dir), getattr(data, "player_rows", None))
    records = {r.market: r for r in props.measure(graded)}

    row = games.set_index("game_id").loc[game.game_id]
    game_side = game_rows(detail, row, spread_record)
    prop_side = []
    for item in table.to_dict("records"):
        item["label"] = props.MARKET_LABELS[item["market"]]
        item["verdict"] = verdict.prop(records.get(item["market"]))
        prop_side.append(item)

    captured = snapshot["captured_at"].iloc[0] if len(snapshot) else None
    if captured is not None:
        data.projection_provenance = [*getattr(data, "projection_provenance", []),
                                      *capture.snapshot_provenance(settings.data_dir, game.game_id,
                                                                   captured)]
    books = sorted(set(table["book"])) if len(table) else []
    data.betting = BettingView(
        summary=verdict.summary([r["verdict"] for r in game_side],
                                [r["verdict"] for r in prop_side]),
        game_rows=game_side, prop_rows=prop_side, prop_records=list(records.values()),
        price_records=record.published(getattr(detail, "backtest", None)),
        spread_record=spread_record, total_record=total_record,
        snapshot_window=None if snapshot.empty else snapshot["window"].iloc[0],
        snapshot_at=None if captured is None else captured.to_pydatetime(),
        book_note=(f"Prices from {', '.join(books)}; the first of "
                   f"{', '.join(props.PREFERRED_BOOKS)} that priced each line." if books else ""),
        credits=credits_panel(settings.data_dir, game.game_id, now, remaining),
        notes=notes,
    )
    # A missing key is an expected state, reported once as a note; only a
    # request that failed is a warning.
    failed = ("rejected", "Could not reach", "allowance is spent", "returned")
    return warnings + [n for n in notes if any(word in n for word in failed)]
