"""The betting page's ledgers and verdicts, on hand-built games and prices.

Pinned here: a ledger row is never rewritten by a later build, a game is
scored once, line movement is signed toward the model, props are priced from
one named book and graded void when the player did not play, and nothing is
ever called anything but "no" or "not measured" without a record behind it.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from browns_report.betting import lines, props, verdict
from browns_report.insight import projection as contract
from browns_report.projections import players

KICKOFF = pd.Timestamp("2026-09-20 17:00", tz="UTC")


# ---------------------------------------------------------------------------
# Game lines
# ---------------------------------------------------------------------------

def _games(finished=False, **overrides):
    row = dict(game_id="g1", season=2026, week=2, home_team="TB", away_team="CLE",
               kickoff_utc=KICKOFF, finished=finished, spread_line=8.5, total_line=41.5,
               home_spread_odds=-108.0, away_spread_odds=-112.0, over_odds=-110.0,
               under_odds=-110.0, home_moneyline=-395.0, away_moneyline=310.0,
               result=np.nan, total=np.nan)
    row.update(overrides)
    return pd.DataFrame([row])


def _slate(margin=3.9, total=43.2):
    return pd.DataFrame([dict(game_id="g1", season=2026, week=2, home_team="TB", away_team="CLE",
                              kickoff_utc=KICKOFF, projected_margin=margin,
                              projected_total=total)])


def test_a_logged_line_is_never_rewritten(tmp_path):
    midweek = (KICKOFF - pd.Timedelta(hours=70)).to_pydatetime()
    rows = lines.slate_rows(_slate(), _games(), observed_at=midweek)
    assert len(rows) == 1 and rows[0]["window"] == "midweek"
    assert lines.record(tmp_path, rows) == 1
    # A later build in the same window, with a different number, changes nothing.
    again = lines.slate_rows(_slate(margin=9.0), _games(spread_line=7.0), observed_at=midweek)
    assert lines.record(tmp_path, again) == 0
    ledger = lines.load(tmp_path)
    assert len(ledger) == 1 and ledger.iloc[0]["projected_margin"] == pytest.approx(3.9)


def test_no_row_is_logged_after_kickoff():
    late = (KICKOFF + pd.Timedelta(minutes=5)).to_pydatetime()
    assert lines.slate_rows(_slate(), _games(), observed_at=late) == []


def test_movement_is_signed_toward_the_model_and_a_game_is_scored_once(tmp_path):
    early = (KICKOFF - pd.Timedelta(hours=70)).to_pydatetime()
    late = (KICKOFF - pd.Timedelta(hours=2)).to_pydatetime()
    lines.record(tmp_path, lines.slate_rows(_slate(margin=3.9), _games(), observed_at=early))
    lines.record(tmp_path, lines.slate_rows(_slate(margin=3.9), _games(spread_line=7.5),
                                            observed_at=late))
    # Closed at TB by 7: the line moved 1.5 toward the model's TB by 3.9.
    # TB won by 3, so the model's side (CLE +7) won against the close.
    final = _games(finished=True, spread_line=7.0, total_line=42.5, result=3.0, total=41.0)
    spread, total = lines.measure(lines.load(tmp_path), final)
    assert spread.games == 1 and spread.toward == 1 and spread.away == 0
    assert spread.mean_points == pytest.approx(1.5)
    assert spread.side_games == 1 and spread.side_wins == 1
    # Total opened 41.5, model 43.2, closed 42.5: toward. Finished 41, under the close.
    assert total.toward == 1 and total.side_wins == 0
    assert not spread.enough


def test_an_unfinished_game_is_not_scored(tmp_path):
    early = (KICKOFF - pd.Timedelta(hours=70)).to_pydatetime()
    lines.record(tmp_path, lines.slate_rows(_slate(), _games(), observed_at=early))
    spread, _ = lines.measure(lines.load(tmp_path), _games())
    assert spread.games == 0


# ---------------------------------------------------------------------------
# Props
# ---------------------------------------------------------------------------

def _projection(name="Bucky Irving", gsis="00-1", median=57.0):
    quantiles = {0.1: 19.0, 0.25: 38.0, 0.5: median, 0.75: 80.0, 0.9: 114.0}
    market = players.MarketProjection("rushing_yards", "Rushing yards", "yards", median, 19.0,
                                      114.0, quantiles)
    return players.PlayerProjection(gsis_id=gsis, player=name, team="TB", position="RB",
                                    status=None, games=29, snap_share=0.6,
                                    markets={"rushing_yards": market}, touchdown=0.44)


def _snapshot(captured=KICKOFF - pd.Timedelta(hours=2)):
    base = dict(game_id="g1", window="pregame", captured_at=captured, book_updated=None)
    return pd.DataFrame([
        {**base, "book": "fanduel", "market": "rushing_yards", "player": "Bucky Irving",
         "side": "over", "line": 62.5, "american": -120.0},
        {**base, "book": "fanduel", "market": "rushing_yards", "player": "Bucky Irving",
         "side": "under", "line": 62.5, "american": -110.0},
        {**base, "book": "draftkings", "market": "rushing_yards", "player": "Bucky Irving",
         "side": "over", "line": 62.5, "american": -115.0},
        {**base, "book": "draftkings", "market": "rushing_yards", "player": "Bucky Irving",
         "side": "under", "line": 62.5, "american": -105.0},
        {**base, "book": "draftkings", "market": "touchdown", "player": "Bucky Irving",
         "side": "yes", "line": None, "american": 120.0},
        {**base, "book": "draftkings", "market": "rushing_yards", "player": "Somebody Else",
         "side": "over", "line": 20.5, "american": -110.0},
    ])


def test_props_are_priced_from_one_named_book_and_unknown_players_dropped():
    table = props.price_table(_snapshot(), [_projection()])
    assert set(table["player"]) == {"Bucky Irving"}
    rush = table[table["market"] == "rushing_yards"].iloc[0]
    assert rush["book"] == "draftkings" and rush["over_american"] == -115
    assert rush["p_fair"] == pytest.approx((1 / 1.8696) / (1 / 1.8696 + 1 / 1.9524), abs=1e-3)
    # 62.5 sits between the 50th (57) and 75th (80) percentiles.
    assert 0.25 < rush["p_model"] < 0.5
    td = table[table["market"] == "touchdown"].iloc[0]
    assert td["p_model"] == pytest.approx(0.44) and pd.isna(td["p_fair"])
    assert td["break_even_over"] == pytest.approx(1 / 2.2)


def test_two_books_on_different_lines_give_one_row_per_player_and_market():
    snapshot = _snapshot()
    base = dict(game_id="g1", window="pregame", captured_at=snapshot["captured_at"].iloc[0],
                book_updated=None, player="Bucky Irving", market="rushing_yards")
    alternates = pd.DataFrame([
        {**base, "book": "draftkings", "side": "over", "line": 70.5, "american": 130.0},
        {**base, "book": "draftkings", "side": "under", "line": 70.5, "american": -160.0},
    ])
    table = props.price_table(pd.concat([snapshot, alternates]), [_projection()])
    rush = table[table["market"] == "rushing_yards"]
    # draftkings is preferred over fanduel; of its two lines, 62.5 is priced evenly.
    assert len(rush) == 1 and rush.iloc[0]["book"] == "draftkings"
    assert rush.iloc[0]["line"] == 62.5


def test_prop_grading_voids_a_player_who_did_not_play_and_counts_a_game_once(tmp_path):
    early = props.price_table(_snapshot(KICKOFF - pd.Timedelta(hours=40)), [_projection()])
    late = props.price_table(_snapshot(), [_projection()])
    assert props.record(tmp_path, early) == 2 and props.record(tmp_path, late) == 2
    assert props.record(tmp_path, late) == 0
    ledger = props.load(tmp_path)
    played = pd.DataFrame([dict(game_id="g1", gsis_id="00-1", rushing_yards=71.0,
                                receiving_tds=0.0, rushing_tds=1.0)])
    graded = props.grade(ledger, played)
    assert len(graded) == 2 and set(graded["captured_at"]) == {late["captured_at"].iloc[0]}
    assert graded.set_index("market").loc["rushing_yards", "won_over"] == 1.0
    assert graded.set_index("market").loc["touchdown", "won_over"] == 1.0
    assert props.grade(ledger, played.assign(gsis_id="00-9")).empty
    records = {r.market: r for r in props.measure(graded)}
    assert records["rushing_yards"].graded == 1 and not records["rushing_yards"].measured
    assert records["rushing_yards"].needed == props.MIN_GRADED - 1


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------

def _record(rate, games=169):
    return contract.Disagreement(low=4.5, high=6.0, games=games, model_side_rate=rate,
                                 model_error=11.3, market_error=10.4)


def test_the_verdict_is_made_on_the_record_and_says_so_with_every_number():
    """The model said 69.6% for CLE +8.5, the price needed 52.8%, and the page
    said No citing 49.1% -- three numbers with nothing joining them."""
    model_side = verdict.spread(_record(0.491), break_even=0.528, live=None, p_model=0.696,
                                model_side=True)
    assert model_side.action == verdict.BEHIND and model_side.p_record == pytest.approx(0.491)
    for figure in ("69.6%", "49.1%", "52.8%", "4.5 to 6 points", "169"):
        assert figure in model_side.reason, figure
    other = verdict.spread(_record(0.491), break_even=0.519, live=None, p_model=0.304,
                           model_side=False)
    assert other.p_record == pytest.approx(0.509) and "50.9%" in other.reason
    assert "51.9%" in other.reason and other.label == "No"


def test_a_held_out_pass_still_waits_for_the_live_record():
    live = lines.LineRecord("spread", games=50, toward=30, away=10, flat=10, mean_points=0.4,
                            side_games=48, side_wins=26)
    said = verdict.spread(_record(0.56), break_even=0.524, live=live, p_model=0.6, model_side=True)
    assert said.action == verdict.UNMEASURED and "50 of the 200" in said.reason
    enough = lines.LineRecord("spread", games=250, toward=150, away=60, flat=40,
                              mean_points=0.4, side_games=240, side_wins=130)
    assert verdict.spread(_record(0.56), break_even=0.524, live=enough, p_model=0.6,
                          model_side=True).cleared


def test_where_the_market_beat_the_model_its_belief_is_the_estimate():
    said = verdict.market_better(p_model=0.551, p_fair=0.50, break_even=0.524,
                                 evidence="the closing total missed by 10.51 points a game "
                                          "against the model's 10.63")
    assert said.p_record == pytest.approx(0.50) and said.label == "No"
    assert "55.1%" in said.reason and "50.0%" in said.reason and "52.4%" in said.reason
    lower = verdict.market_better(p_model=0.449, p_fair=0.50, break_even=0.524, evidence="x")
    assert " but " not in lower.reason and "even that is below" in lower.reason


def test_an_unmeasured_prop_is_never_more_than_not_measured():
    record = props.PropRecord("receptions", "Receptions", 120, 0.60, 0.70, 80, 0.30)
    said = verdict.prop(record)
    assert said.action == verdict.UNMEASURED and "120 of the 300" in said.reason
    assert verdict.summary([], [said]) == "Nothing to bet: 1 player prop is not yet measured."
