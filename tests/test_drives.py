"""The drive-level candidate model: its drive table and its walk."""

from __future__ import annotations

import numpy as np
import pandas as pd

from browns_report.projections import drives


def _play(drive, posteam, defteam, play_type, yardline, pos_score, pos_post, def_score,
          def_post, qtr=1, diff=0, season_type="REG"):
    return dict(game_id="g", season=2024, season_type=season_type, fixed_drive=drive,
                posteam=posteam, defteam=defteam, play_type=play_type, yardline_100=yardline,
                qtr=qtr, score_differential=diff, posteam_score=pos_score,
                posteam_score_post=pos_post, defteam_score=def_score, defteam_score_post=def_post,
                qb_dropback=1.0 if play_type == "pass" else 0.0)


def test_a_drive_starts_at_its_first_snap_and_is_worth_its_net_points():
    pbp = pd.DataFrame([
        # A takes the kickoff: the kick row shows the 35, the first snap the 75.
        _play(1, "A", "B", "kickoff", 35, 0, 0, 0, 0),
        _play(1, "A", "B", "run", 75, 0, 0, 0, 0),
        _play(1, "A", "B", "pass", 10, 0, 6, 0, 0),
        _play(1, "A", "B", "extra_point", 15, 6, 7, 0, 0),
        # B throws a pick six: -7 for B's drive -- and the try's row names A,
        # the scoring side, as the team with the ball.
        _play(2, "B", "A", "pass", 60, 0, 0, 7, 13),
        _play(2, "A", "B", "extra_point", 15, 13, 14, 0, 0),
        # A returns the next kickoff for a touchdown: no snap, so no rated drive.
        _play(3, "A", "B", "kickoff", 35, 14, 20, 0, 0),
        # Garbage time, and a drive of nothing but kneels.
        _play(4, "B", "A", "pass", 70, 0, 3, 21, 21, qtr=4, diff=-21),
        _play(5, "A", "B", "qb_kneel", 60, 21, 21, 3, 3, qtr=4, diff=18),
    ])
    table = drives.drive_table(pbp).set_index("drive")
    assert list(table.index) == [1, 2, 4, 5]
    assert table.loc[1, "start"] == 75 and table.loc[1, "points"] == 7
    assert table.loc[2, "points"] == -7
    assert (table.loc[1, "dropbacks"], table.loc[1, "rushes"]) == (1, 1)
    assert table.loc[1, "competitive"] and table.loc[2, "competitive"]
    assert not table.loc[4, "competitive"] and not table.loc[5, "competitive"]


def test_preseason_drives_are_left_out():
    pbp = pd.DataFrame([_play(1, "A", "B", "run", 75, 0, 7, 0, 0, season_type="PRE")])
    assert drives.drive_table(pbp).empty


def _history(seed=11):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(6)]
    games, rows = [], []
    for season in (2020, 2021):
        for g in range(60):
            h, a = rng.choice(teams, 2, replace=False)
            gid = f"{season}_{g}"
            games.append(dict(game_id=gid, season=season, home_team=h, away_team=a, finished=True))
            for k in range(22):
                offense, defense = (h, a) if k % 2 == 0 else (a, h)
                rows.append(dict(game_id=gid, season=season, drive=k + 1, offense=offense,
                                 defense=defense, start=float(rng.integers(20, 90)),
                                 points=float(rng.choice([0, 0, 0, 3, 7])), competitive=True))
    return pd.DataFrame(games), pd.DataFrame(rows)


def test_no_later_drive_moves_an_earlier_projection():
    """The Guardians test: identical through one game, different after it, and
    nothing through that game may move -- the spot table included."""
    games, rows = _history()
    pivot = 80
    later = set(games.loc[pivot + 1:, "game_id"])
    changed = rows.copy()
    changed.loc[changed["game_id"].isin(later), "points"] = 7.0
    first = drives.walk(games, rows)
    second = drives.walk(games, changed)
    upto = slice(0, pivot + 1)
    assert np.array_equal(first.margin[upto], second.margin[upto])
    assert np.array_equal(first.total[upto], second.total[upto])
    assert not np.allclose(first.total[pivot + 2:], second.total[pivot + 2:])


def test_an_offense_that_scores_from_everywhere_rates_above_one_that_does_not():
    games, rows = _history()
    rows.loc[rows["offense"] == "T0", "points"] = 7.0
    walk = drives.walk(games, rows)
    last_t0_home = games.index[games["home_team"] == "T0"][-1]
    assert walk.home_points[last_t0_home] > walk.away_points[last_t0_home]


def test_the_garbage_time_variant_skips_those_drives_and_the_default_does_not():
    games, rows = _history()
    rows["competitive"] = True
    blowout = rows["game_id"] == games.loc[5, "game_id"]
    rows.loc[blowout & (rows["offense"] == games.loc[5, "home_team"]), ["points", "competitive"]] = [7.0, False]
    every = drives.walk(games, rows)
    competitive = drives.walk(games, rows, drives.DriveParams(competitive_only=True))
    reference = drives.walk(games, rows.assign(competitive=True), drives.DriveParams(competitive_only=True))
    assert not np.allclose(competitive.margin[6:], reference.margin[6:])
    assert np.allclose(every.margin, reference.margin)
