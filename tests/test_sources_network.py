"""Every source returns what the report expects of it.

Stage 0's gate: a schema check per source, run against the live endpoints.
These fail loudly when a provider renames a column or moves a file, which is
cheaper to learn here than in a half-built report.

Run with: pytest -m network
"""

from __future__ import annotations

import pytest

from browns_report.config import CURRENT_SEASON, ESPN_TEAM_ID, TEAM_ABBR
from browns_report.sources import espn, nflverse, nws
from browns_report.sources.http import Archiver

pytestmark = pytest.mark.network

# Huntington Bank Field, Cleveland.
CLEVELAND_LAT, CLEVELAND_LON = 41.5061, -81.6995

# Browns at Buccaneers, Week 2 2026 -- the first report target.
W2_EVENT_ID = 401872935


@pytest.fixture(scope="session")
def archiver(tmp_path_factory) -> Archiver:
    return Archiver(tmp_path_factory.mktemp("raw"))


def _missing(frame, columns) -> list[str]:
    return sorted(set(columns) - set(frame.columns))


# ---------------------------------------------------------------------------
# nflverse
# ---------------------------------------------------------------------------

SEASONAL_COLUMNS = {
    "pbp": ["game_id", "season_type", "week", "posteam", "defteam", "play_type",
            "epa", "success", "cp", "cpoe", "xpass", "pass_oe", "air_yards",
            "drive", "fixed_drive", "fixed_drive_result", "down", "ydstogo",
            "yardline_100", "run_location", "run_gap", "pass_location",
            "qb_hit", "sack", "fg_prob", "field_goal_result", "wp", "score_differential"],
    "player_stats_week": ["player_id", "team", "week", "season_type", "passing_epa",
                          "passing_cpoe", "rushing_epa", "receiving_epa",
                          "target_share", "wopr"],
    "team_stats_week": ["team", "week", "season_type", "passing_epa", "rushing_epa"],
    "snap_counts": ["game_id", "game_type", "week", "pfr_player_id", "team",
                    "offense_snaps", "offense_pct", "defense_snaps", "defense_pct",
                    "st_snaps", "st_pct"],
    "depth_charts": ["dt", "team", "espn_id", "gsis_id", "pos_grp", "pos_abb",
                     "pos_slot", "pos_rank"],
    "injuries": ["season", "game_type", "team", "week", "gsis_id", "report_status",
                 "practice_status", "report_primary_injury"],
    "rosters_weekly": ["season", "week", "team", "gsis_id", "espn_id", "pfr_id",
                       "position", "status"],
    "pfr_def": ["game_id", "week", "team", "pfr_player_id", "def_pressures",
                "def_times_blitzed", "def_missed_tackles", "def_targets"],
    "pfr_pass": ["game_id", "week", "team", "pfr_player_id", "times_pressured"],
}


@pytest.mark.parametrize("name", sorted(SEASONAL_COLUMNS))
def test_current_season_file_has_expected_columns(archiver, name):
    frame = nflverse.load(archiver, name, season=CURRENT_SEASON)
    assert len(frame) > 0
    assert not _missing(frame, SEASONAL_COLUMNS[name])


STATIC_COLUMNS = {
    "schedules": ["game_id", "season", "game_type", "week", "gameday", "gametime",
                  "away_team", "home_team", "away_score", "home_score", "away_rest",
                  "home_rest", "spread_line", "total_line", "away_moneyline",
                  "home_moneyline", "roof", "surface", "referee", "stadium_id",
                  "espn"],
    "players": ["gsis_id", "espn_id", "pfr_id", "display_name", "position"],
    "ngs_passing": ["season", "season_type", "week", "player_gsis_id",
                    "avg_time_to_throw", "aggressiveness", "completion_percentage_above_expectation"],
    "ngs_rushing": ["season", "week", "player_gsis_id", "rush_yards_over_expected_per_att"],
    "ngs_receiving": ["season", "week", "player_gsis_id", "avg_separation", "avg_yac_above_expectation"],
    "qbr_week": ["season", "game_week", "team_abb", "qbr_total"],
    "officials": ["game_id", "official_name", "position"],
}


@pytest.mark.parametrize("name", sorted(STATIC_COLUMNS))
def test_static_file_has_expected_columns(archiver, name):
    frame = nflverse.load(archiver, name)
    assert len(frame) > 0
    assert not _missing(frame, STATIC_COLUMNS[name])


def test_games_csv_carries_closing_lines(archiver):
    games = nflverse.read_csv(nflverse.fetch_games_csv(archiver))
    assert not _missing(games, ["game_id", "spread_line", "total_line",
                                "away_moneyline", "home_moneyline"])
    browns = games[(games.season == CURRENT_SEASON)
                   & ((games.home_team == TEAM_ABBR) | (games.away_team == TEAM_ABBR))
                   & (games.game_type == "REG")]
    assert len(browns) == 17


def test_participation_is_a_prior_season_layer(archiver):
    frame = nflverse.load(archiver, "participation", season=CURRENT_SEASON - 1)
    assert not _missing(frame, ["nflverse_game_id", "play_id", "offense_personnel",
                                "defense_coverage_type", "defense_man_zone_type"])


def test_an_unpublished_file_is_named_not_raised_as_an_outage(archiver):
    # Participation for the season in progress is never published mid-season.
    with pytest.raises(nflverse.DatasetNotPublished):
        nflverse.fetch_dataset(archiver, "participation", season=CURRENT_SEASON)


def test_id_crosswalk_joins_the_roster(archiver):
    """At least 99% of Browns players who can appear on a card resolve to an
    ESPN id.

    Scoped to active, reserve and inactive players. Cut and practice-squad
    rookies (CUT, DEV) often have no ESPN id yet -- nine of 99 on 2026-09-14,
    against all 48 active players carrying one -- and none of them is ever on
    a card.
    """
    roster = nflverse.load(archiver, "rosters_weekly", season=CURRENT_SEASON)
    players = nflverse.load(archiver, "players")
    latest = roster[(roster.team == TEAM_ABBR)
                    & (roster.week == roster.week.max())]
    browns = latest[latest.status.isin(["ACT", "RES", "INA"])].drop_duplicates("gsis_id")
    joined = browns.merge(players[["gsis_id", "espn_id"]], on="gsis_id",
                          how="left", suffixes=("_roster", "_players"))
    espn = joined["espn_id_players"].fillna(joined["espn_id_roster"])
    share = espn.notna().mean()
    assert share >= 0.99, f"only {share:.1%} of {len(browns)} Browns players carry an ESPN id"


# ---------------------------------------------------------------------------
# ESPN
# ---------------------------------------------------------------------------


def test_depth_chart_parses_into_ranked_slots(archiver):
    rows = espn.parse_depth_chart(
        espn.depth_chart(archiver, season=CURRENT_SEASON, team_id=ESPN_TEAM_ID).json())
    formations = {r["formation"] for r in rows}
    assert "Special Teams" in formations
    slots = {r["slot"] for r in rows}
    assert {"qb", "lt", "c", "rt", "pk", "p"} <= slots
    assert all(isinstance(r["rank"], int) for r in rows)


def test_depth_chart_players_resolve_through_the_crosswalk(archiver):
    rows = espn.parse_depth_chart(
        espn.depth_chart(archiver, season=CURRENT_SEASON, team_id=ESPN_TEAM_ID).json())
    players = nflverse.load(archiver, "players")
    known = set(players["espn_id"].dropna().astype(str).str.replace(r"\.0$", "", regex=True))
    ids = {r["espn_id"] for r in rows}
    share = len(ids & known) / len(ids)
    assert share >= 0.99, f"only {share:.1%} of depth-chart players found in players.parquet"


def test_espn_team_ids_match_espn(archiver):
    from browns_report.teams import CLUBS, abbr_for

    wrong = []
    for club in CLUBS:
        payload = espn._core(f"/teams/{club.espn_id}", archiver).json()
        if abbr_for(payload.get("abbreviation", "")) != club.abbr:
            wrong.append(f"{club.abbr}: id {club.espn_id} is {payload.get('abbreviation')}")
    assert not wrong, wrong


def test_w2_bundle_is_reproducible(tmp_path_factory):
    """Stage 1's gate: two builds of W2 CLE at TB with the same cutoff
    fingerprint identically, and carry provenance for what they read."""
    from datetime import date, datetime, timezone

    from browns_report.config import Settings
    from browns_report.ingest.preview import build_bundle

    root = tmp_path_factory.mktemp("bundle")
    settings = Settings(gcp_project="", bq_dataset="test", bq_location="US",
                        bq_max_bytes_billed=1, raw_archive_dir=root / "raw",
                        output_dir=root / "out", data_dir=root)
    # Monday morning after Week 1: every Sunday game final, Monday night's not
    # yet played. A cutoff in the past keeps the test deterministic whenever
    # it runs.
    as_of = datetime(2026, 9, 14, 12, tzinfo=timezone.utc)
    first = build_bundle(settings, on=date(2026, 9, 14), as_of=as_of, live=False)
    second = build_bundle(settings, on=date(2026, 9, 14), as_of=as_of, live=False)

    assert first.game.game_id == "2026_02_CLE_TB"
    assert first.run_id != second.run_id
    assert first.fingerprint() == second.fingerprint()
    assert set(first.pbp["season_type"]) <= {"REG", "POST"}
    w1 = first.pbp[first.pbp["game_id"] == "2026_01_CLE_JAX"]
    assert len(w1) > 100
    assert all(len(row["sha256"]) == 64 for row in first.provenance())


def test_live_bundle_sees_its_own_snapshots(tmp_path_factory):
    """A live build captures snapshots and must then read them. Its cutoff
    was once stamped before capturing, so every fresh snapshot fell after it
    and the bundle showed no depth charts at all."""
    from datetime import date

    from browns_report.config import Settings
    from browns_report.ingest.preview import build_bundle

    root = tmp_path_factory.mktemp("live")
    settings = Settings(gcp_project="", bq_dataset="test", bq_location="US",
                        bq_max_bytes_billed=1, raw_archive_dir=root / "raw",
                        output_dir=root / "out", data_dir=root)
    bundle = build_bundle(settings, on=date(2026, 9, 14), live=True)
    assert bundle.live
    assert sorted(bundle.espn_depth) == sorted([bundle.game.team, bundle.game.opponent])
    assert all(s.taken_at <= bundle.as_of for s in bundle.espn_depth.values())


def test_team_injuries_parse(archiver):
    page = espn.team_injuries(archiver, team_id=ESPN_TEAM_ID).json()
    assert page["items"], "no injury notes at all"
    row = espn.parse_injury(espn.follow(archiver, page["items"][0]["$ref"]).json())
    assert row["espn_id"] and row["status_code"].startswith("INJURY_STATUS_")


def test_game_summary_has_the_preview_blocks(archiver):
    summary = espn.game_summary(archiver, event_id=W2_EVENT_ID).json()
    assert {"injuries", "pickcenter", "gameInfo", "header"} <= set(summary)


def test_site_web_host_serves_our_client(archiver):
    """ESPN_SITE_BASE is site.web because the site.api CDN blocks some clients
    (curl got a 403 on 2026-09-14). This checks the host we depend on answers
    our own User-Agent, not a browser's."""
    result = espn.game_summary(archiver, event_id=W2_EVENT_ID)
    assert result.http_status == 200


# ---------------------------------------------------------------------------
# Injury reports
# ---------------------------------------------------------------------------


def test_browns_club_site_parses(archiver):
    from browns_report.sources import injury_reports as ir

    html = ir.fetch_club_site(archiver, TEAM_ABBR).text()
    reports = ir.parse_club_site(html)
    if not reports and "injury-report" in html and "d3-legend__injury" in html:
        # Between weekly reports -- after the last game and before Wednesday's
        # first practice report (seen 2026-09-16, 9am ET) -- the club page is
        # served with its injury-report shell and no tables. A redesign drops
        # the shell too, so that still fails below.
        pytest.skip("clevelandbrowns.com is between weekly injury reports")
    assert reports, "no injury tables on clevelandbrowns.com"
    assert TEAM_ABBR in {r.club for r in reports}
    for report in reports:
        assert report.practice_days, report.club_label
        assert set(report.practice_days) <= {"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"}


def test_nfl_com_parses(archiver):
    from browns_report.sources import injury_reports as ir

    html = ir.fetch_nfl_com(archiver).text()
    rows = ir.parse_nfl_com(html)
    assert ir.nfl_com_week(html) is not None
    assert rows, "no rows parsed from NFL.com"
    assert all(r["club"] is not None for r in rows)


# ---------------------------------------------------------------------------
# NWS
# ---------------------------------------------------------------------------


def test_hourly_forecast_parses(archiver):
    rows = nws.parse_hourly(
        nws.hourly_forecast(archiver, lat=CLEVELAND_LAT, lon=CLEVELAND_LON).json())
    assert len(rows) >= 24
    assert rows[0]["temperature_f"] is not None
