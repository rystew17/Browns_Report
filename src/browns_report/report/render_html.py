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
        grid_cell=view.grid_cell, worth=fmt.worth,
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


def render(bundle, data, *, output_dir: Path) -> Path:
    game = bundle.game
    teams = (game.team, game.opponent)
    board = {
        f"{offense}": matchups.matchups_for(data.windows, offense, defense)
        for offense, defense in (teams, teams[::-1])
    }
    watch = matchups.what_to_watch([m for ms in board.values() for m in ms])

    html = build_environment().get_template("report.html").render(
        bundle=bundle, data=data, game=game, teams=teams,
        board=board, watch=watch,
        st_edge=matchups.special_teams_edge(data.windows, teams),
        profile=view.profile_sections(data.windows, teams),
        advanced_title=view.ADVANCED,
        key_stats=view.rows_for(data.windows, teams, view.KEY_STATS),
        summary=view.rows_for(data.windows, teams, view.SUMMARY_METRICS),
        st_rows=view.rows_for(data.windows, teams, view.SPECIAL_TEAMS_ROWS),
        unit_stats={offense: view.unit_rows(data.windows, offense, defense,
                                            sections=(view.UNIT_STATS,))[0][2]
                    for offense, defense in (teams, teams[::-1])},
        units={offense: view.unit_rows(data.windows, offense, defense)
               for offense, defense in (teams, teams[::-1])},
        match_keys=["weighted", "shrunk", *view.keys_for(view.KEY_STATS), "matchup", "worth",
                    *[spec.metric for spec in matchups.UNIT_MATCHUPS], "st_oa_per_game",
                    "pythagorean", "rank"],
        profile_keys=["weighted", "shrunk", *view.keys_for(*[specs for _, groups in view.PROFILE_SECTIONS
                                                   for _, specs in groups]), "rank"],
        unit_keys=["weighted", "shrunk", *view.keys_for(view.UNIT_STATS[2],
                                              *[specs for _, _, specs in view.UNIT_SECTIONS]),
                   "matchup", "worth", "pass_grid", "run_lanes", "rank"],
        st_keys=["weighted", *view.keys_for(view.SPECIAL_TEAMS_ROWS), "rank"],
        health=view.health_rows(data.unit_health, teams),
        depth={club: view.depth_rows(data.depth.get(club), data.snap_shares.get(club),
                                     data.depth_moves.get(club), data.injuries.get(club))
               for club in teams},
        health_keys=["unit_health", "play_rate", "depth_movement", "depth_vs_usage"],
        players={club: view.player_tables(data, club) for club in teams},
        player_keys=["cards", "player_sources", "percentile"],
        play_rate=lambda status, practice: matchup_play_rate(bundle, status, practice),
        games_played={team: view.games_played(data.windows, team) for team in teams},
        glossary=view.glossary(),
        provenance=view.provenance_rows(bundle),
        fade_games=blend.PRIOR_FADE_GAMES,
        generated=fmt.stamp(datetime.now(timezone.utc)),
        git_sha=_git_sha(),
    )
    html = _add_table_semantics(html)

    path = output_path(bundle, output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
