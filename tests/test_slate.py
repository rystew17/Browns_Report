"""The slate report: week selection, and one fit standing in for many.

The property that matters is parity. The slate exists to save build time, not
to be a second, looser model, so a projection taken from the shared fit has to
be the one projecting that game on its own gives, to the last bit.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from browns_report.projections import engine, model
from browns_report.slate import select


def _schedule(rows) -> pd.DataFrame:
    """A schedule frame as the corpus serves it: (season, week, gameday, gametime,
    home, away, home_score, away_score)."""
    frame = pd.DataFrame(rows, columns=["season", "week", "gameday", "gametime",
                                        "home_team", "away_team", "home_score", "away_score"])
    frame["game_id"] = [f"{r.season}_{r.week:02d}_{r.away_team}_{r.home_team}"
                        for r in frame.itertuples()]
    frame["game_type"] = "REG"
    frame["location"] = "Home"
    frame["result"] = frame.home_score - frame.away_score
    frame["total"] = frame.home_score + frame.away_score
    return frame


# ---------------------------------------------------------------------------
# Week selection
# ---------------------------------------------------------------------------


def test_the_slate_is_the_week_of_the_next_kickoff():
    schedule = _schedule([
        (2026, 4, "2026-09-27", "13:00", "CLE", "PIT", 20, 17),
        (2026, 5, "2026-10-01", "20:15", "BAL", "CIN", None, None),
        (2026, 5, "2026-10-04", "13:00", "CLE", "NYJ", None, None),
        (2026, 6, "2026-10-11", "13:00", "CLE", "BUF", None, None),
    ])
    slate = select.find_slate(schedule, as_of=datetime(2026, 9, 30, 12, tzinfo=timezone.utc))
    assert (slate.season, slate.week) == (2026, 5)
    assert len(slate) == 2
    assert list(slate.games["game_id"]) == ["2026_05_CIN_BAL", "2026_05_NYJ_CLE"]


def test_a_sunday_build_keeps_the_thursday_game_but_does_not_project_it():
    """The week's page lists every game. A game already played is a result,
    not a projection, and must not be handed to the engine as one."""
    schedule = _schedule([
        (2026, 5, "2026-10-01", "20:15", "BAL", "CIN", 24, 21),
        (2026, 5, "2026-10-04", "13:00", "CLE", "NYJ", None, None),
    ])
    slate = select.find_slate(schedule, as_of=datetime(2026, 10, 4, 12, tzinfo=timezone.utc))
    assert (slate.season, slate.week) == (2026, 5)
    assert slate.finished_ids == ("2026_05_CIN_BAL",)
    assert list(slate.to_project["game_id"]) == ["2026_05_NYJ_CLE"]


def test_an_out_of_season_build_falls_back_to_the_last_week_played():
    schedule = _schedule([
        (2026, 1, "2026-09-13", "13:00", "CLE", "PIT", 20, 17),
        (2026, 2, "2026-09-20", "13:00", "PIT", "CLE", 14, 28),
    ])
    slate = select.find_slate(schedule, as_of=datetime(2027, 2, 1, tzinfo=timezone.utc))
    assert (slate.season, slate.week) == (2026, 2)
    assert slate.to_project.empty


# ---------------------------------------------------------------------------
# One fit, many games
# ---------------------------------------------------------------------------


def _history(seed: int = 5):
    """Four seasons of results, with the last four games of the last week open."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(8)]
    rows = []
    for season in range(2010, 2014):
        for _ in range(150):
            h, a = rng.choice(teams, 2, replace=False)
            rows.append((season, h, a, int(rng.integers(0, 40)), int(rng.integers(0, 40))))
    frame = pd.DataFrame(rows, columns=["season", "home_team", "away_team",
                                        "home_score", "away_score"])
    frame["game_id"] = [f"g{i}" for i in range(len(frame))]
    frame["result"] = frame.home_score - frame.away_score
    frame["total"] = frame.home_score + frame.away_score
    frame["finished"] = True
    frame["neutral"] = False
    frame["home_qb_id"] = None
    frame["away_qb_id"] = None
    frame["roof"] = "outdoors"
    frame["wind"] = 5.0
    frame["spread_line"] = 1.5
    frame["total_line"] = 44.0
    frame["home_moneyline"] = np.nan
    frame["away_moneyline"] = np.nan
    frame["week"] = np.arange(len(frame)) // 4 % 23 + 1
    frame["kickoff_utc"] = pd.Timestamp("2013-09-01", tz="UTC")
    open_week = frame.index[-4:]
    frame.loc[open_week, "week"] = 99
    frame.loc[open_week, "finished"] = False
    frame.loc[open_week, ["home_score", "away_score", "result", "total"]] = np.nan
    passers = pd.DataFrame(columns=["game_id", "season", "posteam", "passer_player_id",
                                    "dropbacks", "qb_epa"])
    return frame, passers, list(frame.loc[open_week, "game_id"])


def test_a_game_projected_from_the_shared_fit_matches_projecting_it_alone():
    """Every figure a page prints, not only the margin: the one fit has to be
    indistinguishable from fourteen separate ones."""
    games, passers, open_ids = _history()
    fitted = engine.fit(games, passers, season=2013,
                        before_index=int(np.flatnonzero(
                            games["game_id"].to_numpy() == open_ids[0])[0]))

    for game_id in open_ids:
        shared = engine.project_one(fitted, game_id)
        alone = engine.project(games, passers, game_id)
        assert shared.game.margin == pytest.approx(alone.game.margin, abs=1e-12)
        assert shared.game.total == pytest.approx(alone.game.total, abs=1e-12)
        assert shared.game.win_probability == pytest.approx(alone.game.win_probability, abs=1e-12)
        assert shared.cover_probability == pytest.approx(alone.cover_probability, abs=1e-12)
        assert shared.over_probability == pytest.approx(alone.over_probability, abs=1e-12)
        assert shared.game.margin_interval == alone.game.margin_interval
        assert shared.game.key_numbers == alone.game.key_numbers
        assert [d.points for d in shared.game.drivers] == \
               pytest.approx([d.points for d in alone.game.drivers], abs=1e-12)
        assert shared.backtest.games == alone.backtest.games
        assert shared.backtest.spread_error == pytest.approx(alone.backtest.spread_error)
        assert shared.disagreement_table == alone.disagreement_table


def test_the_fit_is_cut_at_the_earliest_game_so_a_thursday_result_stays_out():
    """A Sunday build must read the same history for every game of its week.
    Cutting the fit at each game's own index would let a Thursday result into
    Sunday's record, which the single-game path never does either."""
    games, passers, open_ids = _history()
    first = int(np.flatnonzero(games["game_id"].to_numpy() == open_ids[0])[0])
    fitted = engine.fit(games, passers, season=2013, before_index=first)
    later = engine.fit(games, passers, season=2013, before_index=first + 2)
    assert fitted.summary.games == later.summary.games
    assert fitted.margins.sd == pytest.approx(later.margins.sd, abs=1e-12)


def test_the_shared_fit_walks_the_features_once():
    """The saving is the point: one feature walk and one backtest for the week."""
    games, passers, open_ids = _history()
    calls = {"features": 0, "backtest": 0}
    real_features, real_run = model.features, engine.backtest_mod.run

    def count_features(*args, **kwargs):
        calls["features"] += 1
        return real_features(*args, **kwargs)

    def count_run(*args, **kwargs):
        calls["backtest"] += 1
        return real_run(*args, **kwargs)

    model.features = count_features
    engine.model_mod.features = count_features
    engine.backtest_mod.run = count_run
    try:
        fitted = engine.fit(games, passers, season=2013,
                            before_index=int(np.flatnonzero(
                                games["game_id"].to_numpy() == open_ids[0])[0]))
        for game_id in open_ids:
            engine.project_one(fitted, game_id)
    finally:
        model.features = real_features
        engine.model_mod.features = real_features
        engine.backtest_mod.run = real_run

    assert calls == {"features": 1, "backtest": 1}


# ---------------------------------------------------------------------------
# One player frame for the whole week
# ---------------------------------------------------------------------------


def test_a_slate_player_frame_holds_what_each_game_alone_would():
    """The player model fits itself on every call, so a slate builds one frame
    with every game's candidates in it. Each player's features and projection
    have to be what projecting his game alone gives: the rolling means read
    only rows before his own game either way."""
    from tests.test_player_projections import ROLES, _league
    from browns_report.projections import players

    rows, context = _league()
    games = [
        {"game_id": "2018_01_T01_T00", "season": 2018, "week": 1,
         "home_team": "T00", "away_team": "T01"},
        {"game_id": "2018_01_T03_T02", "season": 2018, "week": 1,
         "home_team": "T02", "away_team": "T03"},
    ]
    context = pd.concat([context, pd.DataFrame(
        [{"game_id": g["game_id"], "home_team": g["home_team"],
          "projected_margin": 3.0, "projected_total": 45.0} for g in games])])
    chosen = [players.Candidate(f"{club}-{i}", f"{club}-{i}", club, position,
                                game_id=game["game_id"])
              for game in games for club in (game["home_team"], game["away_team"])
              for i, (position, _) in enumerate(ROLES)]

    together = players.feature_frame(rows, context, targets=games, candidates=chosen)
    slate_rows = together[together["target"]].set_index("gsis_id")
    assert len(slate_rows) == len(chosen)

    feature_columns = [c for c in together.columns
                       if together[c].dtype.kind == "f" and c != "offense_pct"]
    for game in games:
        alone = players.feature_frame(
            rows, context, target=game,
            candidates=[c for c in chosen if c.game_id == game["game_id"]])
        solo = alone[alone["target"]].set_index("gsis_id")
        pd.testing.assert_frame_equal(
            slate_rows.loc[solo.index, feature_columns].sort_index(),
            solo[feature_columns].sort_index())

    # and the projections come out the same, player for player
    slate_projected = {p.gsis_id: p for p in players.project(together)}
    one_game = players.feature_frame(
        rows, context, target=games[0],
        candidates=[c for c in chosen if c.game_id == games[0]["game_id"]])
    for projected in players.project(one_game):
        shared = slate_projected[projected.gsis_id]
        for key, market in projected.markets.items():
            assert shared.markets[key].median == pytest.approx(market.median, rel=1e-9)
        if projected.touchdown is not None:
            assert shared.touchdown == pytest.approx(projected.touchdown, rel=1e-9)


def test_a_candidate_in_a_slate_has_to_name_its_game():
    """Two games in one frame and a nameless candidate: his opponent would be
    whichever game happened to be first, which is a silently wrong projection."""
    from browns_report.projections import players

    games = [{"game_id": "a", "season": 2026, "week": 1, "home_team": "T0", "away_team": "T1"},
             {"game_id": "b", "season": 2026, "week": 1, "home_team": "T2", "away_team": "T3"}]
    with pytest.raises(ValueError, match="does not name which game"):
        players.feature_frame(pd.DataFrame(), pd.DataFrame(), targets=games,
                              candidates=[players.Candidate("p", "Player", "T0", "WR")])


def test_a_rebuild_never_prints_a_result_it_could_not_have_known():
    """The schedule carries a score the moment a game ends, so a report built
    as of Saturday must not print Sunday's results. Reading the score column
    directly did exactly that: every game of the week came back as played."""
    from types import SimpleNamespace

    from browns_report.slate import render as slate_render

    schedule = _schedule([
        (2026, 4, "2026-10-01", "20:15", "CLE", "PIT", 27, 24),   # played, before the cutoff
        (2026, 4, "2026-10-04", "13:00", "WAS", "IND", 13, 30),   # played, after it
    ])
    slate = select.find_slate(schedule, as_of=datetime(2026, 10, 3, 12, tzinfo=timezone.utc))
    build = SimpleNamespace(slate=slate, games=[], skipped={}, season=2026, week=4,
                            run_id="r", as_of=slate.games["kickoff_utc"].iloc[0])
    notes = {r["game_id"]: r["note"] for r in slate_render.index_rows(build)}
    assert notes["2026_04_PIT_CLE"] == "PIT 24, CLE 27"
    assert "30" not in notes["2026_04_IND_WAS"], "Sunday's result reached a Saturday build"


def test_the_comparison_bar_follows_the_better_club_not_the_bigger_number():
    """Las Vegas allowed touchdowns on 70.1% of red-zone trips against Kansas
    City's 57.9%, and a bar drawn from the figures gave Las Vegas the longer
    half: the worse defence looked like the better one. Half of these rows are
    "allowed" rows, and the metric's own name cannot say which way they run,
    because a defensive row carries the offensive metric's name. The rank can:
    1st is the best in the league at that row whichever way the figure goes.
    """
    from types import SimpleNamespace

    from browns_report.slate import view as slate_view

    def cell(value, rank):
        return SimpleNamespace(value=value, rank=rank, teams=32)

    def row(label, away, home, kind="pct"):
        return SimpleNamespace(label=label, kind=kind,
                               cells={("blend", "KC"): away, ("blend", "LV"): home})

    rows = [
        # Lower is better and Kansas City is better: it takes the longer half.
        row("Red-zone touchdown rate allowed", cell(0.579, 11), cell(0.701, 26)),
        # Higher is better and Las Vegas is better: so does it.
        row("Turnover margin per game", cell(0.5, 5), cell(1.0, 1), kind="signed"),
    ]
    out = slate_view.comparison(rows, ("KC", "LV"), lambda v, k: str(v))
    allowed, turnovers = out
    assert allowed.away_share > 0.5, "the worse red-zone defence held the longer bar"
    assert turnovers.away_share < 0.5, "the worse turnover margin held the longer bar"

    # A row nobody is ranked on gets no bar rather than a meaningless half.
    unranked = [row("Something", cell(1.0, None), cell(2.0, None))]
    assert slate_view.comparison(unranked, ("KC", "LV"), lambda v, k: str(v))[0].away_share is None
