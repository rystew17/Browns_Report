"""Everything the team-first pages show, computed from one ReportBundle.

This is the last computing step before rendering. It reads only the bundle
and returns plain data: no fetching, no formatting.

Windows:

* `season` -- the season in progress, every finished game
* `last3`, `last5` -- each team's most recent games *within* the season, so a
  window never mixes two rosters; early in a season they hold fewer games,
  and the page shows how many
* `prior` -- the previous season
* `blend` -- the window the report leads with: mostly `season`, with `prior`
  filling in while the season is young (see `metrics.blend`)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from browns_report.metrics import adjusted as adjusted_mod
from browns_report.metrics import blend
from browns_report.metrics import depth as depth_mod
from browns_report.metrics import injuries as injuries_mod
from browns_report.metrics import players as players_mod
from browns_report.metrics import select_cards
from browns_report.metrics import unit_health
from browns_report.metrics import units_map
from browns_report.metrics import drives as drives_mod
from browns_report.metrics import profile, results, team, units
from browns_report.metrics.plays import prepare

ADJUSTED_UNITS = {"all": "is_scrimmage", "pass": "is_dropback", "run": "is_designed_run"}

# Counting stats credited by the official scorer. The play columns this
# report carries do not name every tackler, so these are taken as published
# rather than half-derived.
PUBLISHED_COLUMNS = (
    # the familiar box-score line
    "completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
    "sacks_suffered", "carries", "rushing_yards", "rushing_tds",
    "receptions", "targets", "receiving_yards", "receiving_tds",
    # defense
    "def_tackles_solo", "def_tackles_with_assist", "def_tackles_for_loss",
    "def_sacks", "def_qb_hits", "def_interceptions", "def_pass_defended",
    "def_fumbles_forced",
    # kicking and punting
    "fg_made", "fg_att", "fg_long", "pat_made", "pat_att",
    "pt_att", "pt_net_yards", "pt_inside_20",
)

# Counting totals are ranked against position peers, but the page prints that
# rank only when it is a leaderboard figure (see `view.NOTABLE_COUNT_RANK`).
# Ranking every total is noise -- zero tackles came back "117th of 188".
#
# Only unambiguous production is listed here. Interceptions thrown and sacks
# taken are totals where more is worse, and attempts and targets measure
# opportunity rather than performance; none of them carry a direction in
# `players.DIRECTIONS`, so `rank_within_position` skips them either way.
RANKED_COUNTS: tuple[str, ...] = (
    "passing_yards", "passing_tds",
    "rushing_yards", "rushing_tds",
    "receptions", "receiving_yards", "receiving_tds",
    "tackles", "def_tackles_for_loss", "def_sacks", "def_qb_hits",
    "def_interceptions", "def_pass_defended", "def_fumbles_forced",
)
TREND_RATES = ("epa_per_play", "success_rate")


@dataclass
class TeamReportData:
    teams: tuple[str, str]
    seasons: tuple[int, int]
    windows: dict[str, profile.WindowProfile]
    records: dict[str, results.Record]
    prior_records: dict[str, results.Record]
    adjusted: dict[str, pd.DataFrame]            # "season:pass", "prior:all", ...
    schedule_strength: dict[str, pd.DataFrame]   # "season", "prior"
    series: dict[str, dict[str, pd.DataFrame]] = field(default_factory=dict)
    pass_grids: dict[tuple[str, str, str], pd.DataFrame] = field(default_factory=dict)
    run_lanes: dict[tuple[str, str, str], pd.DataFrame] = field(default_factory=dict)
    # Stage 4: the depth chart, the injury read-out and what they leave a unit.
    depth: dict[str, pd.DataFrame] = field(default_factory=dict)
    depth_moves: dict[str, pd.DataFrame] = field(default_factory=dict)
    depth_flags: dict[str, pd.DataFrame] = field(default_factory=dict)
    snap_shares: dict[str, pd.DataFrame] = field(default_factory=dict)
    injuries: dict[str, list] = field(default_factory=dict)
    unit_health: dict[str, list] = field(default_factory=dict)
    health_window: dict[str, str] = field(default_factory=dict)
    # Stage 5: the supporting players.
    cards: dict[str, list] = field(default_factory=dict)
    player_rates: dict[tuple[str, str, str], pd.DataFrame] = field(default_factory=dict)
    player_pct: dict[tuple[str, str], pd.DataFrame] = field(default_factory=dict)
    player_rank: dict[tuple[str, str], pd.DataFrame] = field(default_factory=dict)
    player_count_rank: dict[str, pd.DataFrame] = field(default_factory=dict)
    player_published: dict[tuple[str, str], pd.DataFrame] = field(default_factory=dict)
    player_ngs: dict[tuple[str, str], pd.DataFrame] = field(default_factory=dict)
    player_pfr: dict[tuple[str, str, str], pd.DataFrame] = field(default_factory=dict)
    # Stage 7: filled by `projections.attach`, which walks history the bundle
    # does not carry. None when no projection could be built.
    projection: object | None = None
    projection_detail: object | None = None
    projection_provenance: list = field(default_factory=list)
    # Player medians, ranges and touchdown chances for the offensive cards,
    # and how that model has done held out.
    player_projections: list = field(default_factory=list)
    player_backtest: object | None = None
    # Stage 8: the game history and player-games the projections read, kept so
    # the betting page can grade ledgers without walking history again, and
    # the page itself.
    game_history: object | None = None
    player_rows: object | None = None
    betting: object | None = None


def _records(games: pd.DataFrame, season: int) -> dict[str, results.Record]:
    rows = games[games["season"] == season]
    return {team_: results.record(group) for team_, group in rows.groupby("team", sort=True)}


def build(bundle) -> TeamReportData:
    current_season, prior_season = bundle.seasons[1], bundle.seasons[0]
    plays = prepare(bundle.pbp)
    drive_rows = drives_mod.drive_table(plays)
    finished = bundle.finished_games

    specs = (
        profile.WindowSpec("season", current_season),
        profile.WindowSpec("last3", current_season, 3),
        profile.WindowSpec("last5", current_season, 5),
        profile.WindowSpec("prior", prior_season),
    )
    windows = {spec.label: profile.build_window(plays, drive_rows, finished, spec)
               for spec in specs}
    # The window the report leads with: mainly this season, some of last.
    windows["blend"] = blend.blend_window(windows["season"], windows["prior"])

    games = results.team_games(finished)
    adjusted: dict[str, pd.DataFrame] = {}
    strength: dict[str, pd.DataFrame] = {}
    for label, season in (("season", current_season), ("prior", prior_season)):
        season_plays = plays[plays["season"] == season]
        for unit, mask in ADJUSTED_UNITS.items():
            adjusted[f"{label}:{unit}"] = adjusted_mod.adjusted_epa(season_plays, mask=mask)
        strength[label] = adjusted_mod.strength_of_schedule(
            games[games["season"] == season], adjusted[f"{label}:all"])

    data = TeamReportData(
        teams=bundle.teams, seasons=bundle.seasons, windows=windows,
        records=_records(games, current_season),
        prior_records=_records(games, prior_season),
        adjusted=adjusted, schedule_strength=strength,
    )

    for label, season in (("season", current_season), ("prior", prior_season)):
        season_plays = plays[plays["season"] == season]
        totals = {side: team.game_totals(season_plays, side) for side in team.SIDES}
        for club in bundle.teams:
            ids = windows[label].games.get(club, [])
            for side in team.SIDES:
                side_totals = totals[side][totals[side]["team"] == club]
                for rate in TREND_RATES:
                    data.series.setdefault(club, {})[f"{label}:{side}:{rate}"] = \
                        profile.weekly_series(side_totals, ids, rate=rate)
                data.pass_grids[(club, side, label)] = units.pass_grid(
                    plays, team=club, side=side, game_ids=ids)
                data.run_lanes[(club, side, label)] = units.run_lanes(
                    plays, team=club, side=side, game_ids=ids)

    # -- depth chart, injuries and unit health -------------------------------
    club_rows = injuries_mod.from_club_site(bundle.club_injuries)
    nfl_rows = injuries_mod.from_nfl_com(bundle.nfl_injuries)
    espn_rows = injuries_mod.from_espn(
        bundle.espn_injuries
        or ((bundle.espn_summary or {}).get("injuries") if bundle.espn_summary else None))
    weekly_rows = injuries_mod.from_weekly_file(bundle.injuries_weekly)
    merged = injuries_mod.merge(club_rows, nfl_rows, weekly_rows, espn_rows)

    for club in bundle.teams:
        # Snap weights come from this season when it has games, last season
        # otherwise, so a Week 1 preview still weights a unit properly.
        season_games = windows["season"].games.get(club, [])
        prior_games = windows["prior"].games.get(club, [])
        data.health_window[club] = "season" if season_games else "prior"
        weight = blend.prior_share(len(season_games))
        # Only players still on the club count, filtered before blending so the
        # per-unit renormalization hands a departed player's snaps to the men
        # who will actually take them.
        shares = depth_mod.blended_shares(
            depth_mod.current_players(
                depth_mod.unit_shares(bundle.snaps, team=club, game_ids=season_games),
                bundle.rosters, team=club),
            depth_mod.current_players(
                depth_mod.unit_shares(bundle.snaps, team=club, game_ids=prior_games),
                bundle.rosters, team=club),
            weight)
        listed_rows = depth_mod.listed(bundle.depth_history, team=club, as_of=bundle.as_of)
        data.snap_shares[club] = shares
        data.depth[club] = listed_rows
        data.depth_moves[club] = depth_mod.changes_only(
            depth_mod.movement(bundle.depth_history, team=club, as_of=bundle.as_of))
        data.depth_flags[club] = depth_mod.disagreements(listed_rows, shares)
        data.injuries[club] = injuries_mod.for_team(merged, club)
        data.unit_health[club] = unit_health.build(shares, data.injuries[club],
                                                   bundle.base_rates)
        data.cards[club] = select_cards.select(shares, listed_rows, data.injuries[club])

    # -- supporting players --------------------------------------------------
    # Rates are computed league-wide so a player can be ranked against his
    # position, then the two clubs' rows are taken from that.
    for role in players_mod.ROLE_ID:
        totals = players_mod.game_totals(plays, role)
        for label in ("season", "prior"):
            league_ids = [gid for ids in windows[label].games.values() for gid in ids]
            summed = players_mod.sum_games(totals, league_ids)
            rates = players_mod.rates(summed, role)
            if role == "receiving" and not rates.empty:
                rates = players_mod.shares(rates)
            data.player_pct[(role, label)] = players_mod.percentiles(
                rates, list(players_mod.RATES[role]), role)
            # Ranks against position peers who cleared the workload, so a
            # figure prints as "3rd of 41" instead of floating free.
            if not rates.empty:
                rates = rates.copy()
                rates["unit"] = role
                data.player_rank[(role, label)] = players_mod.rank_within_position(
                    rates, list(players_mod.RATES[role]),
                    eligible=players_mod.qualified(rates, role))
            for club in bundle.teams:
                club_rows = rates[rates["team"] == club] if not rates.empty else rates
                data.player_rates[(club, role, label)] = club_rows

    for label, season in (("season", current_season), ("prior", prior_season)):
        # League-wide published totals first: a tackle count only means
        # something against everyone else at the position.
        league_ids = [gid for ids in windows[label].games.values() for gid in ids]
        league_published = players_mod.published_totals(
            bundle.player_week, league_ids, PUBLISHED_COLUMNS)
        if not league_published.empty:
            league_published = league_published.copy()
            league_published["tackles"] = (
                league_published.get("def_tackles_solo", 0)
                + league_published.get("def_tackles_with_assist", 0))
            league_published["unit"] = [units_map.unit_for_position(p)
                                        for p in league_published["position"]]
            data.player_count_rank[label] = players_mod.rank_within_position(
                league_published, RANKED_COUNTS)
        for club in bundle.teams:
            ids = windows[label].games.get(club, [])
            published = (league_published[league_published["team"] == club]
                         if not league_published.empty else league_published)
            data.player_published[(club, label)] = published
            for kind, frame in bundle.pfr.items():
                data.player_pfr[(club, kind, label)] = players_mod.pfr_advanced(
                    frame[frame["team"] == club] if "team" in frame.columns else frame,
                    ids, bundle.players)
        for kind in ("passing", "rushing", "receiving"):
            data.player_ngs[(kind, label)] = players_mod.next_gen(
                bundle.ngs[kind], season=season)
    return data
