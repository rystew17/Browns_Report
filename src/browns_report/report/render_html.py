"""Render a ReportBundle and its TeamReportData to one self-contained HTML file.

The renderer formats; it never computes. Every figure on the page was produced
by `metrics/` before it got here, and `report/view.py` only chooses and labels
them.
"""

from __future__ import annotations

import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from browns_report.config import REPO_ROOT
from browns_report.insight import findings, notes, story, voice
from browns_report.metrics import blend, matchups
from browns_report.report import format as fmt
from browns_report.report import view
from browns_report.teams import BY_ABBR

TEMPLATE_DIR = Path(__file__).parent / "templates"


def _git_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def build_environment() -> Environment:
    env = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        autoescape=select_autoescape(["html"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters.update(
        epa=fmt.epa, pct=fmt.pct, points=fmt.points, number=fmt.number,
        integer=fmt.integer, ordinal=fmt.ordinal, stamp=fmt.stamp, signed=fmt.signed_number,
    )
    env.globals.update(
        fmtv=fmt.value, tier=fmt.rank_tier, level=fmt.level_tier,
        worth_tier=fmt.worth_tier, grid_class=fmt.grid_class, lane_class=fmt.lane_class,
        sparkline=fmt.sparkline, kickoff_et=fmt.kickoff_et, missing=fmt.missing,
        grid_cell=view.grid_cell, worth=fmt.worth, worth_to=fmt.worth_unsigned,
        short_label=view.short_label,
        club_name=lambda abbr: BY_ABBR[abbr].name if abbr in BY_ABBR else abbr,
    )
    return env


def _add_table_semantics(html: str) -> str:
    """Give every header cell a scope, so a screen reader can pair value to column.

    The lookahead matters: `<th` is a prefix of `<thead`, and a pattern without
    it rewrites every table head into a malformed cell (guards-report learned
    this across 218 tables).
    """
    return re.sub(r"<th(?=[\s>])(?![^>]*scope=)", '<th scope="col"', html)


def matchup_play_rate(bundle, status: str | None, practice: str | None):
    """The measured play rate behind a designation, for the injury table."""
    from browns_report.metrics import injury_base_rates

    return injury_base_rates.probability(bundle.base_rates, status, practice)


def output_path(bundle, output_dir: Path) -> Path:
    game = bundle.game
    return output_dir / f"{game.gameday}_{game.away}-at-{game.home}.html"


def _notes(game, data, teams, board, profile, player_tables, st_rows,
           st_phase_rows, units) -> dict:
    """Every written block on the page, as a story told from the rows the
    tables print.

    `insight.story` says what each team is good and bad at and where those
    meet; `insight.notes` keeps the projection and prop prose. Nothing is
    generated, and every figure in a sentence is a figure a table beside it
    prints.
    """
    ledger = voice.Ledger()
    rows = [row for _, groups in profile for _, group_rows in groups for row in group_rows]
    health_found = findings.health_findings(data.unit_health, teams)
    played = {club: len(data.windows["season"].games.get(club, [])) for club in teams}

    game_note = [story.margin_sentence(rows, (game.away, game.home), data.records)]
    game_note += story.deciding([m for ms in board.values() for m in ms])
    brief = story.health_brief(health_found, teams)
    if brief:
        game_note.append(brief)
    sample = story.sample_story(played, teams, game.season)
    if sample:
        game_note.append(sample)

    # Phase totals are never weighted, so they are read from this season once
    # there is enough of it, and from last season before then.
    phase_window = ("season"
                    if min(len(data.windows["season"].games.get(c, [])) for c in teams)
                    >= findings.MIN_PHASE_GAMES else "prior")
    return {
        "game_note": game_note,
        "profile_story": [(story.city(club), story.identity(rows, club)) for club in teams],
        "unit_story": {offense: story.matchup_story(board[offense]) for offense in teams},
        "health_story": story.health_story(health_found, teams),
        "depth_story": story.depth_story(
            findings.depth_findings(data.depth_flags, teams, data.unit_health)),
        "st_story": story.special_teams_story(st_rows, st_phase_rows, teams,
                                              phase_window=phase_window, season=game.season),
        "player_story": {
            (club, key): story.player_story(found)
            for club in teams
            for key, found in findings.player_findings_by_table(
                player_tables[club], club).items()},
        "projection_note": notes.projection_note(getattr(data, "projection", None), ledger),
        "player_projection_note": notes.player_projection_note(
            getattr(data, "player_projections", []), getattr(data, "player_backtest", None),
            ledger, teams=teams),
    }


def render(bundle, data, *, output_dir: Path) -> Path:
    game = bundle.game
    teams = (game.team, game.opponent)
    board = {
        f"{offense}": matchups.matchups_for(data.windows, offense, defense)
        for offense, defense in (teams, teams[::-1])
    }
    watch = matchups.what_to_watch([m for ms in board.values() for m in ms])
    profile = view.profile_sections(data.windows, teams)
    player_tables = {club: view.player_tables(data, club) for club in teams}
    st_rows = view.rows_for(data.windows, teams, view.SPECIAL_TEAMS_ROWS)
    st_phase_rows = view.rows_for(data.windows, teams, view.SPECIAL_TEAMS_PHASES)
    units = {offense: view.unit_rows(data.windows, offense, defense)
             for offense, defense in (teams, teams[::-1])}
    written = _notes(game, data, teams, board, profile, player_tables, st_rows,
                     st_phase_rows, units)

    html = build_environment().get_template("report.html").render(
        bundle=bundle, data=data, game=game, teams=teams,
        board=board, watch=watch,
        st_edge=matchups.special_teams_edge(data.windows, teams),
        profile=profile,
        advanced_title=view.ADVANCED,
        key_stats=view.rows_for(data.windows, teams, view.KEY_STATS),
        summary=view.rows_for(data.windows, teams, view.SUMMARY_METRICS),
        st_rows=st_rows,
        unit_stats={offense: view.unit_rows(data.windows, offense, defense,
                                            sections=(view.UNIT_STATS,))[0][2]
                    for offense, defense in (teams, teams[::-1])},
        units=units,
        health=view.health_rows(data.unit_health, teams),
        depth={club: view.depth_rows(data.depth.get(club), data.snap_shares.get(club),
                                     data.depth_moves.get(club), data.injuries.get(club))
               for club in teams},
        players=player_tables, **written,
        play_rate=lambda status, practice: matchup_play_rate(bundle, status, practice),
        games_played={team: view.games_played(data.windows, team) for team in teams},
        **view.page_glossary_keys(),
        glossary=view.glossary(),
        provenance=view.provenance_rows(bundle, getattr(data, "projection_provenance", [])),
        fade_games=blend.PRIOR_FADE_GAMES,
        generated=fmt.stamp(datetime.now(timezone.utc)),
        git_sha=_git_sha(),
    )
    html = _add_table_semantics(html)

    path = output_path(bundle, output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
