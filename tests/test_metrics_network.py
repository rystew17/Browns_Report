"""Stage 2's gate: our reading of play-by-play agrees with nflverse, and the
report's metrics hold their invariants on a full real season (2025).

Run with: pytest -m network
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from browns_report.ingest import boundaries
from browns_report.ingest.corpus import Corpus
from browns_report.ingest.preview import PBP_COLUMNS
from browns_report.metrics import drives, profile, published, results, special_teams
from browns_report.metrics.plays import prepare

pytestmark = pytest.mark.network

SEASON = 2025
FAR_FUTURE = datetime(2030, 1, 1, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Corpus:
    return Corpus(tmp_path_factory.mktemp("corpus"))


@pytest.fixture(scope="module")
def season(corpus):
    schedule = boundaries.with_kickoffs(corpus.read("schedules"))
    finished = boundaries.finished_games(schedule[schedule["season"] == SEASON], as_of=FAR_FUTURE)
    raw = corpus.read("pbp", SEASON, columns=sorted(set(PBP_COLUMNS) | set(published.COLUMNS)))
    plays = prepare(boundaries.competitive_plays(raw, finished["game_id"]))
    return {"schedule": finished, "raw": raw, "plays": plays,
            "drives": drives.drive_table(plays)}


def test_published_team_totals_match_nflverse(corpus, season):
    ours = published.team_totals(season["raw"]).set_index(["game_id", "team"])
    theirs = corpus.read("team_stats_week", SEASON).set_index(["game_id", "team"])
    columns = [c for c in ours.columns if c in theirs.columns]
    assert len(columns) >= 14
    report = {}
    for column in columns:
        a = ours[column].reindex(theirs.index).fillna(0).to_numpy(dtype=float)
        b = theirs[column].fillna(0).to_numpy(dtype=float)
        mismatches = int((np.abs(a - b) > 1e-6).sum())
        report[column] = mismatches
    allowed = {c: published.KNOWN_EXCEPTIONS.get(c, 0) for c in columns}
    over = {c: n for c, n in report.items() if n > allowed[c]}
    assert not over, f"mismatched team-games beyond known exceptions: {over}"


def test_league_offense_equals_league_defense(season):
    window = profile.build_window(season["plays"], season["drives"], season["schedule"],
                                  profile.WindowSpec("season", SEASON))
    off, dfn = window.league["offense"], window.league["defense"]
    assert off["epa_per_play"] == pytest.approx(dfn["epa_per_play"])
    assert off["plays"] == dfn["plays"]
    assert window.league["drives_offense"]["points_per_drive"] == pytest.approx(
        window.league["drives_defense"]["points_per_drive"])
    ranks = window.ranks["offense"]["epa_per_play"]
    assert len(ranks) == 32 and ranks.min() == 1 and ranks.max() <= 32
    # Special teams over league average is zero-sum by construction.
    st = window.special_teams
    for column in ("st_oa", "fg_epa_oa", "kick_return_epa_oa", "punt_return_epa_oa"):
        assert st[column].sum() == pytest.approx(0.0, abs=1e-6), column
    assert "st_oa_per_game" in window.ranks["special_teams"]


def test_traditional_yardage_matches_nflverse(corpus, season):
    """Rushing yards and net passing yards against the published team totals."""
    from browns_report.metrics import team

    ours = team.game_totals(season["plays"], "offense").set_index(["game_id", "team"])
    theirs = corpus.read("team_stats_week", SEASON).set_index(["game_id", "team"])
    rush = ours["rush_yards"].reindex(theirs.index).fillna(0)
    net_pass = ours["net_pass_yards"].reindex(theirs.index).fillna(0)
    # nflverse stores `sack_yards_lost` as a negative number (2025: min -77,
    # max 0), so net passing yards ADD it. Subtracting missed 491 of 570
    # team-games -- every one in which a sack happened.
    net_target = theirs["passing_yards"] + theirs["sack_yards_lost"]
    rush_miss = int(((rush - theirs["rushing_yards"]).abs() > 0.5).sum())
    pass_miss = int(((net_pass - net_target).abs() > 0.5).sum())
    # A lateral after a catch credits the passer differently; allow 1%.
    assert rush_miss <= len(theirs) * 0.01, rush_miss
    assert pass_miss <= len(theirs) * 0.01, pass_miss

    total = ours["total_yards"].reindex(theirs.index).fillna(0)
    total_target = net_target + theirs["rushing_yards"]
    assert int(((total - total_target).abs() > 0.5).sum()) <= len(theirs) * 0.01


def test_player_totals_match_nflverse(corpus, season):
    """Stage 5's gate: per-player atoms reproduce the published player stats.

    Compared per player-game, which is the strictest form: a season total can
    hide two errors that cancel.
    """
    from browns_report.metrics import players

    published = corpus.read("player_stats_week", SEASON)
    published = published[published["game_id"].isin(set(season["schedule"]["game_id"]))]
    published = published.set_index(["game_id", "player_id"])

    checks = {
        "passing": [("attempts", "attempts"), ("completions", "completions"),
                    ("pass_yards", "passing_yards")],
        "rushing": [("carries", "carries"), ("rush_yards", "rushing_yards")],
        "receiving": [("targets", "targets"), ("receptions", "receptions"),
                      ("receiving_yards", "receiving_yards")],
    }
    report = {}
    for role, pairs in checks.items():
        ours = players.game_totals(season["plays"], role).set_index(["game_id", "player_id"])
        for mine, theirs in pairs:
            a = ours[mine].reindex(published.index).fillna(0).to_numpy(dtype=float)
            b = published[theirs].fillna(0).to_numpy(dtype=float)
            report[f"{role}.{mine}"] = int((np.abs(a - b) > 0.5).sum())
    # A lateral credits yards differently; everything else must be exact.
    limit = len(published) * 0.005
    over = {k: v for k, v in report.items() if v > limit}
    assert not over, f"{over} of {len(published)} player-games (limit {limit:.0f})"


def test_scoring_is_zero_sum(season):
    window = profile.build_window(season["plays"], season["drives"], season["schedule"],
                                  profile.WindowSpec("season", SEASON))
    league = window.league["scoring"]
    assert league["points_per_game"] == pytest.approx(league["points_allowed_per_game"])
    assert window.offense["turnover_margin_per_game"].sum() == pytest.approx(0.0, abs=1e-9) or \
        abs((window.offense["turnover_margin_per_game"] * window.offense["games"]).sum()) < 1e-6


def test_drive_points_reconcile_with_final_scores(season):
    games = results.team_games(season["schedule"]).set_index(["game_id", "team"])
    by_drive = season["drives"].groupby(["game_id", "team"])["points"].sum()
    gap = games["points_for"] - by_drive.reindex(games.index).fillna(0)
    # Offense drive points never exceed the final score, and what is left is
    # made of safeties (2) and non-offensive touchdowns (6-8 each).
    assert (gap >= 0).all()
    assert (gap == 0).mean() > 0.8
    assert set(gap.unique()) <= {0, 2, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16}


def test_drives_per_team_game_are_plausible(season):
    per_game = season["drives"].groupby(["game_id", "team"]).size()
    assert 9 <= per_game.mean() <= 13
    assert per_game.min() >= 5


def test_team_report_from_the_w2_bundle(tmp_path_factory):
    """End to end: bundle for W2 CLE at TB, then every team-page figure."""
    from datetime import date

    from browns_report.config import Settings
    from browns_report.ingest.preview import build_bundle
    from browns_report.metrics import team_report

    root = tmp_path_factory.mktemp("w2")
    settings = Settings(gcp_project="", bq_dataset="test", bq_location="US",
                        bq_max_bytes_billed=1, raw_archive_dir=root / "raw",
                        output_dir=root / "out", data_dir=root)
    # Monday morning: Sunday's games final, Monday night (DEN at KC) not played.
    bundle = build_bundle(settings, on=date(2026, 9, 14),
                          as_of=datetime(2026, 9, 14, 12, tzinfo=timezone.utc), live=False)
    data = team_report.build(bundle)

    from browns_report.teams import BY_ABBR

    season_window = data.windows["season"]
    assert set(BY_ABBR) - set(season_window.offense.index) == {"DEN", "KC"}
    assert season_window.games["CLE"] == ["2026_01_CLE_JAX"]
    browns = data.records["CLE"]
    assert (browns.label, browns.points_for, browns.points_against) == ("0-1", 10, 34)
    assert data.prior_records["CLE"].games >= 17
    assert len(data.windows["prior"].offense) == 32
    assert set(data.adjusted["prior:pass"]["team"]) >= {"CLE", "TB"}
    grid = data.pass_grids[("CLE", "offense", "season")]
    assert len(grid) == 9 and grid["attempts"].sum() > 20
    trend = data.series["CLE"]["prior:offense:epa_per_play"]
    assert len(trend) == data.prior_records["CLE"].games
    coaching = season_window.coaching
    assert coaching.loc["CLE", "penalties_per_game"] >= 0
    assert season_window.offense.loc["CLE", "neutral_seconds_per_play"] > 0


def test_punts_and_kickoffs_are_zero_sum(season):
    totals = special_teams.game_totals(season["plays"])
    assert totals["punt_epa"].sum() + totals["punt_return_epa"].sum() == pytest.approx(0, abs=1e-6)
    assert totals["kick_return_epa"].sum() + totals["kick_coverage_epa"].sum() == pytest.approx(0, abs=1e-6)
    fg = totals["fg_attempts"].sum()
    assert fg > 900 and 0.7 < totals["fg_made"].sum() / fg < 0.95
