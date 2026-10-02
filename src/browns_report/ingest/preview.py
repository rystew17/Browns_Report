"""Assembling everything one report reads into a ReportBundle.

The bundle is the boundary between fetching and computing. Everything after
it -- metrics, rendering, prose -- reads only the bundle, so everything a
report says traces to a row in here and a row in `provenance()`.

**Cutoff.** A bundle is built *as of* a moment: the build time, or kickoff if
that is earlier, or an explicit `as_of` for rebuilding an old report. Every
row obeys it: only games finished before it, only snapshots taken at or before
it.

**Live parts.** The ESPN game summary (posted lines, FPI, injury notes) and
the weather forecast exist only in the present. They are fetched when
building for a game that has not kicked off, are archived like any payload,
and are left out of `fingerprint()` -- the same exemption guards-report makes
for its live game feed. Everything else is reproducible: two builds with the
same corpus and cutoff fingerprint identically.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any

import pandas as pd

from browns_report.config import COMPETITIVE_SEASON_TYPES, TEAM_ABBR, Settings
from browns_report.ingest import boundaries, snapshots
from browns_report.ingest.capture import capture
from browns_report.ingest.corpus import Corpus
from browns_report.ingest.game import GameContext, find_game, game_by_id
from browns_report.metrics import injury_base_rates
from browns_report.sources import espn, nws
from browns_report.sources.http import Archiver
from browns_report.teams import abbr_for
from browns_report.venues import VENUES, forecast_applies

# Play-by-play columns the report reads. Loading all 372 costs ~174 MB a
# season in memory; this subset is what the metrics need. All verified present
# in the 2026 file on 2026-09-14.
PBP_COLUMNS = (
    "play_id", "game_id", "season", "season_type", "week", "home_team", "away_team",
    "posteam", "defteam", "posteam_type", "game_date", "qtr", "quarter_seconds_remaining",
    "half_seconds_remaining", "game_seconds_remaining", "game_half", "down", "ydstogo",
    "yardline_100", "goal_to_go", "yards_gained", "play_type", "pass", "rush",
    "pass_attempt", "rush_attempt", "complete_pass", "incomplete_pass", "interception",
    "fumble", "fumble_lost", "sack", "qb_hit", "qb_dropback", "qb_scramble", "qb_kneel",
    "qb_spike", "shotgun", "no_huddle", "pass_length", "pass_location", "air_yards",
    "yards_after_catch", "run_location", "run_gap", "epa", "wpa", "success", "cp", "cpoe",
    "xpass", "pass_oe", "xyac_epa", "qb_epa", "ep", "passer_player_id", "passer_player_name",
    "rusher_player_id", "rusher_player_name", "receiver_player_id", "receiver_player_name",
    "touchdown", "pass_touchdown", "rush_touchdown", "return_touchdown", "td_team",
    "first_down", "first_down_pass", "first_down_rush", "first_down_penalty",
    "third_down_converted", "third_down_failed", "fourth_down_converted",
    "fourth_down_failed", "penalty", "penalty_type", "penalty_team", "penalty_yards",
    "field_goal_attempt", "field_goal_result", "kick_distance", "fg_prob",
    "extra_point_attempt", "extra_point_result", "punt_attempt", "kickoff_attempt",
    "punt_blocked", "punt_inside_twenty", "touchback", "return_yards", "return_team",
    "special_teams_play", "st_play_type", "drive", "fixed_drive", "fixed_drive_result",
    "drive_start_yard_line", "drive_end_yard_line", "drive_play_count",
    "drive_time_of_possession", "drive_first_downs", "drive_inside20",
    "drive_ended_with_score", "drive_start_transition", "drive_end_transition",
    "posteam_score", "defteam_score", "score_differential", "posteam_score_post",
    "defteam_score_post", "wp", "def_wp", "vegas_wp", "tackled_for_loss", "sack_player_id",
    "half_sack_1_player_id", "half_sack_2_player_id", "qb_hit_1_player_id",
    "qb_hit_2_player_id", "interception_player_id", "pass_defense_1_player_id",
    "pass_defense_2_player_id", "forced_fumble_player_1_player_id",
    "tackle_for_loss_1_player_id", "timeout", "timeout_team", "aborted_play",
    "two_point_attempt", "two_point_conv_result", "play_deleted", "replay_or_challenge",
    "replay_or_challenge_result", "total_home_score", "total_away_score", "result",
    "total", "spread_line", "total_line", "roof", "surface", "temp", "wind", "stadium_id",
    "home_coach", "away_coach", "div_game", "location", "series", "series_success",
    "out_of_bounds", "desc",
)

PLAYER_COLUMNS = ("gsis_id", "espn_id", "pfr_id", "pff_id", "display_name",
                  "position", "position_group", "headshot")


@dataclass
class ReportBundle:
    run_id: str
    built_at: datetime
    as_of: datetime
    live: bool
    game: GameContext
    seasons: tuple[int, int]  # (prior, current)

    schedule: pd.DataFrame
    finished_games: pd.DataFrame
    pbp: pd.DataFrame
    team_week: pd.DataFrame
    player_week: pd.DataFrame
    snaps: pd.DataFrame
    depth_nflverse: pd.DataFrame
    depth_history: pd.DataFrame
    base_rates: pd.DataFrame
    injuries_weekly: pd.DataFrame
    rosters: pd.DataFrame
    players: pd.DataFrame
    ngs: dict[str, pd.DataFrame]
    pfr: dict[str, pd.DataFrame]
    ftn: pd.DataFrame
    participation_prior: pd.DataFrame

    club_injuries: list[dict] | None = None
    club_injuries_snapshot: snapshots.Snapshot | None = None
    nfl_injuries: list[dict] | None = None
    nfl_injuries_snapshot: snapshots.Snapshot | None = None
    espn_injuries: list[dict] | None = None
    espn_injuries_snapshot: snapshots.Snapshot | None = None
    espn_depth: dict[str, snapshots.Snapshot] = field(default_factory=dict)

    # Live-only (excluded from the fingerprint).
    espn_summary: dict[str, Any] | None = None
    forecast: dict[str, Any] | None = None

    warnings: list[str] = field(default_factory=list)
    _corpus_provenance: list[dict] = field(default_factory=list)
    _fetch_provenance: list[dict] = field(default_factory=list)

    @property
    def teams(self) -> tuple[str, str]:
        return (self.game.team, self.game.opponent)

    # -- reproducibility -----------------------------------------------------

    def frames(self) -> dict[str, pd.DataFrame]:
        out = {
            "schedule": self.schedule, "finished_games": self.finished_games,
            "pbp": self.pbp, "team_week": self.team_week, "player_week": self.player_week,
            "snaps": self.snaps, "depth_nflverse": self.depth_nflverse,
            "depth_history": self.depth_history, "base_rates": self.base_rates,
            "injuries_weekly": self.injuries_weekly, "rosters": self.rosters,
            "players": self.players, "ftn": self.ftn,
            "participation_prior": self.participation_prior,
        }
        out.update({f"ngs_{k}": v for k, v in self.ngs.items()})
        out.update({f"pfr_{k}": v for k, v in self.pfr.items()})
        return out

    def fingerprint(self) -> str:
        """sha256 over everything reproducible in the bundle."""
        digest = hashlib.sha256()
        context = asdict(self.game)
        digest.update(json.dumps(
            {"game": context, "as_of": self.as_of, "seasons": self.seasons},
            sort_keys=True, default=str).encode())
        for name in sorted(self.frames()):
            frame = self.frames()[name]
            digest.update(name.encode())
            digest.update("\x1f".join(map(str, frame.columns)).encode())
            try:
                digest.update(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
            except TypeError:  # unhashable cells (lists); fall back to text
                digest.update(frame.to_json(orient="split", index=False).encode())
        snaps = [self.club_injuries_snapshot, self.nfl_injuries_snapshot,
                 self.espn_injuries_snapshot,
                 *[self.espn_depth[k] for k in sorted(self.espn_depth)]]
        for snap in snaps:
            digest.update((snap.path.name if snap else "none").encode())
        return digest.hexdigest()

    def provenance(self) -> list[dict]:
        rows = [{"kind": "corpus", **row} for row in self._corpus_provenance]
        rows += [{"kind": "fetch", **row} for row in self._fetch_provenance]
        snaps = [self.club_injuries_snapshot, self.nfl_injuries_snapshot,
                 self.espn_injuries_snapshot, *self.espn_depth.values()]
        for snap in snaps:
            if snap is not None:
                rows += [{"kind": f"snapshot:{snap.kind}", "snapshot": snap.path.name, **p}
                         for p in snap.provenance]
        return rows


# ---------------------------------------------------------------------------
# Selecting snapshot content for a game
# ---------------------------------------------------------------------------


def club_reports_for_game(snapshot: snapshots.Snapshot | None,
                          game: GameContext) -> list[dict] | None:
    """A club site's reports, only if they are for this game's matchup.

    Early in a week the page still shows last week's opponent. Those tables
    are not this game's report, and are not used as if they were.
    """
    if snapshot is None:
        return None
    reports = snapshot.payload.get("reports", [])
    clubs = {r.get("club") for r in reports}
    return reports if clubs == {game.home, game.away} else None


def nfl_rows_for_game(snapshot: snapshots.Snapshot | None,
                      game: GameContext) -> list[dict] | None:
    if snapshot is None or snapshot.payload.get("week") != game.week:
        return None
    rows = [r for r in snapshot.payload.get("rows", [])
            if set(r.get("matchup") or []) == {game.home, game.away}]
    return rows or None


def kickoff_hour(rows: list[dict], kickoff: datetime) -> dict | None:
    """The forecast hour containing kickoff, if the forecast reaches it."""
    for row in rows:
        start = datetime.fromisoformat(row["start"])
        if start <= kickoff < start + timedelta(hours=1):
            return row
    return None


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def _filter_season_type(frame: pd.DataFrame) -> pd.DataFrame:
    if "season_type" in frame.columns:
        return frame[frame["season_type"].isin(COMPETITIVE_SEASON_TYPES)].copy()
    return frame


@dataclass
class LeagueFrames:
    """The corpus reads that do not depend on which game is being built.

    Two seasons of play-by-play, snap counts, the weekly files, the published
    player tables and the measured designation rates are the same for every
    game of a week, and reading them again per game is most of a bundle's
    cost. A slate reads them once with one cutoff and hands them to each
    bundle; a single-game build reads its own, as it always has.

    The frames here are league-wide. `build_bundle` still filters the depth
    chart, the injury file and the roster to the game's two clubs, so a
    bundle, its fingerprint and everything downstream are unchanged.
    """

    season: int
    prior: int
    cutoff: datetime
    schedule_all: pd.DataFrame
    schedule: pd.DataFrame
    finished: pd.DataFrame
    pbp: pd.DataFrame
    snaps: pd.DataFrame
    team_week: pd.DataFrame
    player_week: pd.DataFrame
    depth_history: pd.DataFrame
    base_rates: pd.DataFrame
    injuries: pd.DataFrame
    rosters: pd.DataFrame
    players: pd.DataFrame
    ngs: dict[str, pd.DataFrame]
    pfr: dict[str, pd.DataFrame]
    ftn: pd.DataFrame
    participation: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def load_league(
    corpus: Corpus,
    *,
    season: int,
    cutoff: datetime,
    schedule_all: pd.DataFrame | None = None,
) -> LeagueFrames:
    """Read everything a week's bundles share, as of one cutoff."""
    prior = season - 1
    seasons = [prior, season]
    warnings: list[str] = []
    schedule_all = (boundaries.with_kickoffs(corpus.read("schedules"))
                    if schedule_all is None else schedule_all)

    schedule = boundaries.competitive_games(
        schedule_all[schedule_all["season"].isin(seasons)])
    finished = boundaries.finished_games(schedule, as_of=cutoff)
    raw_pbp = corpus.read("pbp", seasons, columns=PBP_COLUMNS)
    finished, waiting = boundaries.with_play_by_play(finished, raw_pbp["game_id"].unique())
    if waiting:
        warnings.append(f"finished but awaiting play-by-play, left out: {', '.join(waiting)}")
    finished_ids = set(finished["game_id"])

    pbp = boundaries.competitive_plays(raw_pbp, finished_ids)
    del raw_pbp
    snaps = boundaries.competitive_snaps(corpus.read("snap_counts", seasons), finished_ids)
    team_week = _filter_season_type(corpus.read("team_stats_week", seasons))
    player_week = _filter_season_type(corpus.read("player_stats_week", seasons))
    depth_history = corpus.read("depth_charts", season)
    # How often a designation actually means a player plays, measured from the
    # seasons before this one.
    base_rates = injury_base_rates.table_from_corpus(corpus, season=season)
    injuries = corpus.read("injuries", season)
    rosters = corpus.read("rosters_weekly", season)
    players = corpus.read("players", columns=PLAYER_COLUMNS)

    ngs = {}
    for kind in ("passing", "rushing", "receiving"):
        frame = _filter_season_type(corpus.read(f"ngs_{kind}"))
        ngs[kind] = frame[frame["season"].isin(seasons)].copy()

    pfr = {}
    for kind in ("pass", "rush", "rec", "def"):
        frame = corpus.read(f"pfr_{kind}", seasons)
        pfr[kind] = frame[frame["game_id"].isin(finished_ids)].copy() if "game_id" in frame else frame

    ftn = corpus.read("ftn_charting", seasons)
    if "nflverse_game_id" in ftn.columns:
        ftn = ftn[ftn["nflverse_game_id"].isin(finished_ids)].copy()
    participation = corpus.read("participation", prior)

    return LeagueFrames(
        season=season, prior=prior, cutoff=cutoff, schedule_all=schedule_all,
        schedule=schedule, finished=finished, pbp=pbp, snaps=snaps,
        team_week=team_week, player_week=player_week, depth_history=depth_history,
        base_rates=base_rates, injuries=injuries, rosters=rosters, players=players,
        ngs=ngs, pfr=pfr, ftn=ftn, participation=participation, warnings=warnings)


def build_bundle(
    settings: Settings,
    *,
    on: date | None = None,
    game_id: str | None = None,
    as_of: datetime | None = None,
    live: bool | None = None,
    team: str = TEAM_ABBR,
    corpus: Corpus | None = None,
    league: LeagueFrames | None = None,
) -> ReportBundle:
    built_at = datetime.now(timezone.utc)
    corpus = corpus or Corpus(settings.data_dir / "corpus")
    archiver = Archiver(settings.raw_archive_dir)
    snapshot_root = settings.data_dir / "snapshots"

    schedule_all = (league.schedule_all if league is not None
                    else boundaries.with_kickoffs(corpus.read("schedules")))
    if game_id:
        game = game_by_id(schedule_all, game_id, team=team)
    else:
        game = find_game(schedule_all, team=team, on=on or built_at.date())

    kickoff = game.kickoff_utc or built_at
    if live is None:
        live = as_of is None and built_at < kickoff
    season, prior = game.season, game.season - 1
    teams = {game.home, game.away}
    warnings: list[str] = []

    if live:
        warnings += capture(snapshot_root, archiver, game=game)
        # The cutoff is taken after capturing, not before: a cutoff stamped at
        # the start of the build falls seconds before the snapshots it just
        # took, and the bundle then silently ignores its own captures.
        built_at = datetime.now(timezone.utc)
    # Never later than the build itself: a cutoff in the future would let the
    # final-score buffer pass for a game that is still being played.
    cutoff = min(as_of or built_at, built_at, kickoff)

    if league is None:
        league = load_league(corpus, season=season, cutoff=cutoff,
                             schedule_all=schedule_all)
    elif league.cutoff != cutoff:
        # A shared read is only shared if every bundle reading it obeys the
        # same boundary. Silently mixing two cutoffs would put a result in one
        # game's history and withhold it from another's.
        raise ValueError(f"shared frames were read as of {league.cutoff}, "
                         f"this bundle's cutoff is {cutoff}")
    warnings += league.warnings

    schedule, finished = league.schedule, league.finished
    pbp, snaps = league.pbp, league.snaps
    team_week, player_week = league.team_week, league.player_week
    base_rates, players = league.base_rates, league.players
    ngs, pfr, ftn, participation = league.ngs, league.pfr, league.ftn, league.participation

    depth_history = league.depth_history[league.depth_history["team"].isin(teams)].copy()
    depth = boundaries.snapshot_at(depth_history, as_of=cutoff)

    injuries = league.injuries
    injuries = injuries[(injuries["week"] == game.week) & injuries["team"].isin(teams)].copy()

    rosters = league.rosters
    rosters = rosters[rosters["team"].isin(teams) & (rosters["week"] <= game.week)]
    if not rosters.empty:
        rosters = rosters[rosters["week"] == rosters["week"].max()].copy()

    club_snap = None
    club_reports = None
    for key in (game.team, game.opponent):
        snap = snapshots.latest(snapshot_root, kind="club_injuries", key=key,
                                season=season, as_of=cutoff)
        reports = club_reports_for_game(snap, game)
        if reports is not None:
            club_snap, club_reports = snap, reports
            break

    nfl_snap = snapshots.latest(snapshot_root, kind="nfl_injuries", key="league",
                                season=season, as_of=cutoff)
    nfl_rows = nfl_rows_for_game(nfl_snap, game)
    if nfl_rows is None:
        nfl_snap = None

    espn_depth = {}
    for key in (game.team, game.opponent):
        snap = snapshots.latest(snapshot_root, kind="espn_depth", key=key,
                                season=season, as_of=cutoff)
        if snap is not None:
            espn_depth[key] = snap

    # ESPN's statuses, from the snapshot rather than the live call, so a
    # rebuild reads what was known at its cutoff.
    espn_injuries_snap = snapshots.latest(snapshot_root, kind="espn_injuries",
                                          key=game.game_id, season=season, as_of=cutoff)
    if espn_injuries_snap is None and TEAM_ABBR in teams:
        # Snapshots taken before these were keyed by game all shared the key
        # "game", and every one of them was taken for a Cleveland game. Only a
        # Cleveland game may read them: without that condition a slate page
        # for two other clubs falls back to Cleveland's old statuses, which
        # contribute nothing to it and put a source in its audit that it never
        # really used.
        espn_injuries_snap = snapshots.latest(snapshot_root, kind="espn_injuries",
                                              key="game", season=season, as_of=cutoff)
    espn_injuries = None if espn_injuries_snap is None else espn_injuries_snap.payload

    summary = None
    forecast = None
    if live:
        if game.espn_event_id:
            try:
                payload = espn.game_summary(archiver, event_id=game.espn_event_id).json()
                summary = {
                    "injuries": [{**row, "club": abbr_for(row["espn_team"] or "")}
                                 for row in espn.parse_summary_injuries(payload)],
                    "pickcenter": espn.parse_pickcenter(payload),
                    "predictor": espn.parse_predictor(payload),
                    "competitors": espn.parse_competitors(payload),
                    "weather": (payload.get("gameInfo") or {}).get("weather"),
                }
            except Exception as exc:  # noqa: BLE001 -- live context is additive
                warnings.append(f"ESPN summary: {type(exc).__name__}: {exc}")
        if game.kickoff_utc and forecast_applies(game.stadium_id, game.roof):
            venue = VENUES[game.stadium_id]
            try:
                rows = nws.parse_hourly(
                    nws.hourly_forecast(archiver, lat=venue.lat, lon=venue.lon).json())
                forecast = kickoff_hour(rows, game.kickoff_utc)
                if forecast is None:
                    warnings.append("forecast does not reach kickoff yet")
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"NWS forecast: {type(exc).__name__}: {exc}")

    return ReportBundle(
        run_id=uuid.uuid4().hex[:12], built_at=built_at, as_of=cutoff, live=live,
        game=game, seasons=(prior, season),
        schedule=schedule, finished_games=finished, pbp=pbp, team_week=team_week,
        player_week=player_week, snaps=snaps, depth_nflverse=depth,
        depth_history=depth_history, base_rates=base_rates,
        injuries_weekly=injuries, rosters=rosters, players=players, ngs=ngs, pfr=pfr,
        ftn=ftn, participation_prior=participation,
        club_injuries=club_reports, club_injuries_snapshot=club_snap,
        nfl_injuries=nfl_rows, nfl_injuries_snapshot=nfl_snap, espn_depth=espn_depth,
        espn_injuries=espn_injuries, espn_injuries_snapshot=espn_injuries_snap,
        espn_summary=summary, forecast=forecast, warnings=warnings,
        _corpus_provenance=corpus.provenance(),
        _fetch_provenance=[r.provenance() for r in archiver.written],
    )
