"""The player projection engine, on hand-built plays and games.

Each test pins a property the backtest showed matters or a bug caught on the
way: box scores that match the published stats' rules, a player on the field
with no touches counting as a zero, leak-free features, calibrated quantiles,
the discrete receptions market, the receiving-yards floor, and a cached
backtest that is the backtest.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from browns_report.projections import attach, players


# ---------------------------------------------------------------------------
# Box scores
# ---------------------------------------------------------------------------

def _play(**fields):
    base = dict(game_id="g1", season=2025, season_type="REG", posteam="CLE", yardline_100=50,
                two_point_attempt=0, pass_attempt=0, rush_attempt=0, sack=0, complete_pass=0,
                interception=0, passer_player_id=None, passing_yards=np.nan,
                receiver_player_id=None, receiving_yards=np.nan, rusher_player_id=None,
                rushing_yards=np.nan, pass_touchdown=0, rush_touchdown=0, td_player_id=None,
                td_team=None, touchdown=0)
    base.update(fields)
    return base


def test_box_scores_follow_the_published_rules():
    pbp = pd.DataFrame([
        _play(pass_attempt=1, complete_pass=1, passer_player_id="qb", passing_yards=12,
              receiver_player_id="wr", receiving_yards=12),
        # A sack is a dropback, not an attempt.
        _play(pass_attempt=1, sack=1, passer_player_id="qb"),
        # A two-point try counts for nothing.
        _play(pass_attempt=1, complete_pass=1, two_point_attempt=1, passer_player_id="qb",
              passing_yards=2, receiver_player_id="wr", receiving_yards=2),
        _play(pass_attempt=1, complete_pass=1, passer_player_id="qb", passing_yards=8,
              receiver_player_id="wr", receiving_yards=8, yardline_100=8, pass_touchdown=1,
              touchdown=1, td_player_id="wr", td_team="CLE"),
        _play(rush_attempt=1, rusher_player_id="rb", rushing_yards=3, yardline_100=3,
              rush_touchdown=1, touchdown=1, td_player_id="rb", td_team="CLE"),
        # An interception returned for a score belongs to the defense.
        _play(pass_attempt=1, interception=1, passer_player_id="qb", receiver_player_id="wr",
              touchdown=1, td_player_id="cb", td_team="JAX"),
        _play(pass_attempt=1, season_type="PRE", passer_player_id="qb", passing_yards=99,
              complete_pass=1, receiver_player_id="wr", receiving_yards=99),
    ])
    box = players.box_scores(pbp).set_index("gsis_id")
    assert box.loc["qb", "attempts"] == 3 and box.loc["qb", "completions"] == 2
    assert box.loc["qb", "passing_yards"] == 20 and box.loc["qb", "interceptions"] == 1
    assert box.loc["wr", "targets"] == 3 and box.loc["wr", "receptions"] == 2
    assert box.loc["wr", "receiving_yards"] == 20 and box.loc["wr", "receiving_tds"] == 1
    assert box.loc["wr", "rz_targets"] == 1
    assert box.loc["rb", "carries"] == 1 and box.loc["rb", "rushing_tds"] == 1
    assert box.loc["rb", "rz_carries"] == 1
    assert "cb" not in box.index


def test_a_player_on_the_field_with_no_touches_is_a_zero_not_a_gap():
    snaps = pd.DataFrame([
        dict(game_id="g1", season=2025, week=1, team="CLE", opponent="JAX", player="Decoy",
             pfr_player_id="DecoXX00", position="WR", offense_snaps=40, offense_pct=0.6),
        dict(game_id="g1", season=2025, week=1, team="CLE", opponent="JAX", player="Guard",
             pfr_player_id="GuarXX00", position="G", offense_snaps=60, offense_pct=1.0),
        dict(game_id="g1", season=2025, week=1, team="CLE", opponent="JAX", player="Inactive",
             pfr_player_id="InacXX00", position="WR", offense_snaps=0, offense_pct=0.0),
        dict(game_id="g2", season=2025, week=2, team="CLE", opponent="TB", player="Decoy",
             pfr_player_id="DecoXX00", position="WR", offense_snaps=40, offense_pct=0.6),
    ])
    ids = pd.DataFrame({"pfr_id": ["DecoXX00", "GuarXX00", "InacXX00"],
                        "gsis_id": ["00-1", "00-2", "00-3"]})
    played = players.appearances(snaps, ids)
    assert set(played["gsis_id"]) == {"00-1"}
    box = players.box_scores(pd.DataFrame([_play()]))
    rows = players.player_games(box, played, finished_ids={"g1"})
    assert len(rows) == 1 and rows.iloc[0]["receiving_yards"] == 0 and rows.iloc[0]["targets"] == 0


# ---------------------------------------------------------------------------
# A synthetic league
# ---------------------------------------------------------------------------

TEAMS = [f"T{i:02d}" for i in range(12)]
ROLES = (("QB", 1.0), ("RB", 0.6), ("WR", 0.9), ("WR", 0.7), ("TE", 0.8))


def _league(seasons=range(2013, 2018), weeks=17, seed=7):
    """Twelve clubs, five skill players each, with stable talents and noise."""
    rng = np.random.default_rng(seed)
    talent = {f"{team}-{i}": rng.uniform(0.6, 1.4) for team in TEAMS for i in range(len(ROLES))}
    rows, games = [], []
    for season in seasons:
        for week in range(1, weeks + 1):
            order = rng.permutation(TEAMS)
            for home, away in zip(order[::2], order[1::2]):
                game_id = f"{season}_{week:02d}_{away}_{home}"
                games.append(dict(game_id=game_id, home_team=home,
                                  projected_margin=rng.normal(0, 4),
                                  projected_total=rng.normal(44, 3)))
                for team, opponent in ((home, away), (away, home)):
                    for i, (position, share) in enumerate(ROLES):
                        pid = f"{team}-{i}"
                        skill = talent[pid]
                        catches = position in ("WR", "TE", "RB")
                        targets = rng.poisson(6 * skill) if catches else 0
                        receptions = rng.binomial(targets, 0.65)
                        carries = (rng.poisson(14 * skill) if position == "RB"
                                   else rng.poisson(3) if position == "QB" else 0)
                        rows.append(dict(
                            game_id=game_id, season=season, week=week, team=team,
                            opponent=opponent, gsis_id=pid, player=pid, position=position,
                            position_group=position, offense_pct=share,
                            attempts=rng.poisson(33) if position == "QB" else 0,
                            completions=0,
                            passing_yards=(max(rng.normal(230 * skill, 60), 0)
                                           if position == "QB" else 0),
                            passing_tds=0, interceptions=0, targets=targets,
                            receptions=receptions,
                            receiving_yards=receptions * max(rng.normal(11 * skill, 4), 0),
                            carries=carries, rushing_yards=carries * rng.normal(4.3, 2),
                            receiving_tds=rng.binomial(1, 0.15 * skill) if targets else 0,
                            rushing_tds=(rng.binomial(1, 0.2 * skill)
                                         if carries and position == "RB" else 0),
                            rz_targets=rng.poisson(0.5 * skill) if targets else 0,
                            rz_carries=rng.poisson(1.0 * skill) if position == "RB" else 0,
                        ))
    return pd.DataFrame(rows), pd.DataFrame(games)


@pytest.fixture(scope="module")
def league():
    return _league()


def test_features_see_only_earlier_games(league):
    """Rewrite one week's box scores; nothing on or before that week may move."""
    rows, context = league
    changed = rows.copy()
    week = (changed["season"] == 2015) & (changed["week"] == 9)
    for column in ("receiving_yards", "rushing_yards", "passing_yards", "targets", "carries",
                   "receptions", "receiving_tds", "rz_targets"):
        changed.loc[week, column] = changed.loc[week, column] * 7 + 1
    before = players.feature_frame(rows, context)
    after = players.feature_frame(changed, context)
    upto = ((before["season"] < 2015) | ((before["season"] == 2015) & (before["week"] <= 9))).to_numpy()
    columns = ["snap_prior", "team_targets_prior", "team_carries_prior", "rate_logit",
               "red_zone_log", "touches_log", "receiving_yards_index", "rushing_yards_index"]
    # Both frames sort the same rows the same way, so positions line up.
    assert (before["game_id"] == after["game_id"]).all() and (before["gsis_id"] == after["gsis_id"]).all()
    pd.testing.assert_frame_equal(before.loc[upto, columns], after.loc[upto, columns])
    for market in players.MARKETS:
        b = players.market_features(before, market)
        a = players.market_features(after, market)
        pd.testing.assert_frame_equal(b[upto], a[upto])
    # And the week after does move, or the test proves nothing.
    later = ((before["season"] == 2015) & (before["week"] == 10)).to_numpy()
    assert not np.allclose(before.loc[later, "touches_log"], after.loc[later, "touches_log"])


def test_quantile_fit_recovers_known_quantiles():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 10, 20000)
    y = 3 + 2 * x + rng.uniform(-5, 5, x.size)
    X = np.column_stack([np.ones_like(x), x])
    for q in (0.1, 0.5, 0.9):
        beta = players.fit_quantile(X, y, q)
        assert beta[0] == pytest.approx(3 + (q - 0.5) * 10, abs=0.3)
        assert beta[1] == pytest.approx(2, abs=0.05)


def test_a_count_reads_its_quantiles_and_lines_as_whole_numbers():
    assert players.count_quantile(4.3) == 4 and players.count_quantile(5.0) == 4
    assert players.count_quantile(0.4) == 0
    np.testing.assert_array_equal(players.jitter(5), players.jitter(5))
    shown = players.MarketProjection(
        market="receptions", label="Receptions", unit="receptions", median=4, low=1, high=7,
        quantiles={0.1: 2.0, 0.25: 3.5, 0.5: 5.0, 0.75: 6.5, 0.9: 8.0}, discrete=True)
    # Over 4.5 and over 4.2 are the same bet on a count: at least five.
    assert shown.over_probability(4.5) == shown.over_probability(4.2)
    assert shown.over_probability(4.5) == pytest.approx(0.5)
    lines = [shown.over_probability(line) for line in (0.5, 2.5, 4.5, 6.5, 9.5)]
    assert lines == sorted(lines, reverse=True)
    assert lines[0] == pytest.approx(0.9) and lines[-1] == pytest.approx(0.1)


def test_projection_covers_candidates_with_sorted_floored_quantiles(league):
    rows, context = league
    target = {"game_id": "2018_01_T01_T00", "season": 2018, "week": 1,
              "home_team": "T00", "away_team": "T01"}
    context = pd.concat([context, pd.DataFrame([{"game_id": target["game_id"], "home_team": "T00",
                                                 "projected_margin": 3.0,
                                                 "projected_total": 45.0}])])
    chosen = [players.Candidate(f"T00-{i}", f"T00-{i}", "T00", position)
              for i, (position, _) in enumerate(ROLES)]
    frame = players.feature_frame(rows, context, target=target, candidates=chosen)
    projected = {p.gsis_id: p for p in players.project(frame)}
    assert set(projected) == {c.gsis_id for c in chosen}
    qb, rb, wr = projected["T00-0"], projected["T00-1"], projected["T00-2"]
    assert "passing_yards" in qb.markets and qb.touchdown is None
    assert {"rushing_yards", "receiving_yards", "receptions"} <= set(rb.markets)
    assert 0 < wr.touchdown < 1
    for player in projected.values():
        for market in player.markets.values():
            values = [market.quantiles[q] for q in players.QUANTILES]
            assert values == sorted(values)
            assert market.low <= market.median <= market.high
            if market.market == "receiving_yards":
                assert market.low >= 0


def test_a_cached_backtest_is_the_backtest(league, tmp_path):
    rows, context = league
    frame = players.feature_frame(rows, context)
    direct = players.backtest(frame, last_test=2017)
    assert direct is not None and direct.first_season == 2016
    assert {m.market for m in direct.markets} >= {"receiving_yards", "receptions"}
    first = players.cached_backtest(frame, last_test=2017, cache_dir=tmp_path)
    again = players.cached_backtest(frame, last_test=2017, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("player_backtest_*.json"))) == 1
    assert asdict(first) == asdict(direct) == asdict(again)


def test_a_changed_game_model_is_a_new_player_backtest(league):
    """The box scores stay put when the game model changes, but every player
    feature built on its projections moves. A key on the outcomes alone served
    the old record for the new model."""
    rows, context = league
    before = players.feature_frame(rows, context)
    shifted = context.assign(projected_margin=context["projected_margin"] + 3.0)
    after = players.feature_frame(rows, shifted)
    assert players.backtest_key(before, 2017) == players.backtest_key(
        players.feature_frame(rows, context), 2017)
    assert players.backtest_key(before, 2017) != players.backtest_key(after, 2017)


def test_a_derived_cache_is_stale_when_its_columns_or_code_change(tmp_path):
    from browns_report.projections import cache

    def build_rows(frame):
        return frame

    key = {"sha256": "abc", "columns": cache.cache_key(["a", "b"], build_rows)}
    stamp = tmp_path / "stamp.json"
    stamp.write_text(__import__("json").dumps({"season": 2020, **key}))
    assert cache.stamp_matches(stamp, key)
    assert not cache.stamp_matches(stamp, {**key, "columns": cache.cache_key(["a", "b", "c"], build_rows)})
    assert not cache.stamp_matches(stamp, {**key, "columns": cache.cache_key(["a", "b"], players.box_scores)})
    # a stamp written before columns were recorded is stale, not a hit
    stamp.write_text(__import__("json").dumps({"season": 2020, "sha256": "abc"}))
    assert not cache.stamp_matches(stamp, key)


def test_too_little_history_gives_no_backtest(league):
    rows, context = league
    frame = players.feature_frame(rows[rows["season"] == 2013], context)
    assert players.backtest(frame, last_test=2013) is None


class _Card:
    def __init__(self, unit, player, gsis_id, status=None):
        self.unit, self.player, self.gsis_id, self.status = unit, player, gsis_id, status


def test_candidates_are_the_offensive_cards_not_ruled_out():
    class Data:
        cards = {
            "CLE": [_Card("QB", "Watson", "q1"), _Card("OL", "Guard", "o1"),
                    _Card("WR", "Hurt", "w1", "Injured Reserve"),
                    _Card("WR", "Maybe", "w2", "Questionable"), _Card("TE", "NoId", None),
                    _Card("TE", "Healthy", "t1", float("nan"))],
            "TB": [_Card("RB", "Irving", "r1"), _Card("K", "Kicker", "k1")],
        }
    chosen = attach.candidates(Data(), ("CLE", "TB"))
    assert [(c.player, c.status) for c in chosen] == [
        ("Watson", None), ("Maybe", "Questionable"), ("Healthy", None), ("Irving", None)]
