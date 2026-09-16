"""Render a ReportBundle and its TeamReportData to one self-contained HTML file.

The renderer formats; it never computes. Every figure on the page was produced
by `metrics/` before it got here, and `report/view.py` only chooses and labels
them.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from browns_report.config import REPO_ROOT
from browns_report.insight import findings, notes, voice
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


# What a row's source frame is called in prose, for telling two rows with the
# same label apart.
SOURCE_NAMES = {
    "offense": "offense", "drives_offense": "offense",
    "defense": "defense", "drives_defense": "defense",
    "special_teams": "special teams", "coaching": "discipline",
    "scoring": "scoring",
}


def _disambiguated(rows: list) -> list:
    """Qualify a label that means two different things.

    "EPA per dropback" is both a team's own figure and the figure it allows,
    and a sentence lifted out of its table said only "CLE is 31st in EPA per
    dropback" -- twice, about opposite units. Under its own heading the
    context is clear, so only labels that genuinely collide are qualified.
    """
    sources: dict[str, set[str]] = {}
    for row in rows:
        sources.setdefault(row.label, set()).add(SOURCE_NAMES.get(row.source, row.source))
    out = []
    for row in rows:
        side = SOURCE_NAMES.get(row.source, row.source)
        if len(sources[row.label]) <= 1:
            out.append(row)
        elif side == "defense":
            # Worded as the unit pages word it: a defense allows EPA but forces
            # sacks, so "hit-or-sack rate (defense)" reads "defensive ...".
            label = (f"defensive {findings.g_lower(row.label)}"
                     if row.metric in findings.DEFENSE_FORCES
                     else f"{row.label} allowed")
            out.append(replace(row, label=label[:1].upper() + label[1:]))
        elif side == "offense" and sources[row.label] == {"offense", "defense"}:
            out.append(row)
        else:
            out.append(replace(row, label=f"{row.label} ({side})"))
    return out


def _notes(game, data, teams, board, profile, player_tables, st_rows,
           st_phase_rows, units) -> dict:
    """Every written note on the page, from the rows the tables print.

    Nothing is generated. `insight.findings` decides what is worth saying --
    only figures near an end of the league, and only a few per subject -- and
    `insight.notes` says it using figures already on the page, so a sentence
    and the table beside it can never disagree.

    One `voice.Ledger` is shared by every block, so the report works through
    its whole vocabulary before repeating a phrasing anywhere on the page.
    """
    ledger = voice.Ledger()
    rows = _disambiguated([row for _, groups in profile
                           for _, group_rows in groups for row in group_rows])
    team_found = {club: findings.team_findings(rows, club) for club in teams}
    # The whole ranked list, not the few a note prints, so a contrast can reach
    # past the budget for the other half of the team's shape.
    ranked = {club: findings.team_findings(rows, club, budget=50) for club in teams}
    every_matchup = findings.unit_findings([m for ms in board.values() for m in ms])
    health_found = findings.health_findings(data.unit_health, teams)
    played = {club: len(data.windows["season"].games.get(club, [])) for club in teams}

    # The game note is built first so the biggest findings on the page get the
    # first pick of the vocabulary.
    written = {"game_note": notes.game_note(
        game=game, records=data.records, team_findings_by_club=team_found,
        matchup_findings=every_matchup, health_findings=health_found,
        sample_note=notes.sample_sentence(game=game, played=played, teams=teams),
        ledger=ledger)}
    # Direction of travel. Early in a season there are not enough games for the
    # windows to stand apart, so this reads last season's close instead, and
    # says which it is.
    trend_label = ("season"
                   if min(len(data.windows["season"].games.get(c, [])) for c in teams)
                   >= findings.MIN_TREND_GAMES else "prior")
    written["trend_notes"] = notes.trend_notes(
        findings.trend_findings(data.series, teams, label=trend_label), ledger,
        season=game.season)
    pairs = [pair for club in teams for pair in findings.contrasts(ranked[club])]
    written["contrast_notes"] = [notes.contrast_note(pair, ledger) for pair in pairs]
    spent = {(f.club, f.aspect) for pair in pairs for f in pair}
    # The section notes read the same qualified labels, or a section holding
    # both halves of a metric says "EPA per dropback" of opposite units.
    labelled = iter(rows)
    written["section_notes"] = notes.section_notes(
        {group: findings.section_findings([next(labelled) for _ in group_rows], teams,
                                          exclude=spent)
         for _, groups in profile for group, group_rows in groups}, ledger)
    written["unit_notes"] = {
        offense: notes.unit_notes(findings.unit_findings(board[offense]), ledger)
        for offense in teams}
    # One note per section of each unit page, so the tables there are read for
    # the reader rather than merely printed.
    written["unit_stat_notes"] = {
        (offense, key): [notes.team_sentence(finding, ledger)
                         for finding in findings.unit_stat_findings(rows, offense, defense)]
        for offense, defense in (teams, teams[::-1])
        for key, _, rows in units[offense]}
    written["st_notes"] = notes.special_teams_notes(
        findings.special_teams_findings(st_rows, teams), ledger)
    # Phase totals are never weighted -- a one-game total and a seventeen-game
    # total do not mix -- so they are read from this season's window, which is
    # the window the phase table itself prints.
    phase_window = ("season"
                    if min(len(data.windows["season"].games.get(c, [])) for c in teams)
                    >= findings.MIN_PHASE_GAMES else "prior")
    written["st_phase_notes"] = notes.special_teams_notes(
        findings.special_teams_findings(st_phase_rows, teams, window=phase_window),
        ledger, season=game.season)
    written["health_notes"] = notes.health_notes(health_found, ledger)
    written["depth_notes"] = notes.depth_notes(
        findings.depth_findings(data.depth_flags, teams, data.unit_health), ledger)
    # Stage 7 fills `data.projection`; until it does this renders nothing, and
    # the prose for it is already written and tested against the contract in
    # `insight.projection`.
    written["projection_note"] = notes.projection_note(
        getattr(data, "projection", None), ledger)
    written["player_projection_note"] = notes.player_projection_note(
        getattr(data, "player_projections", []), getattr(data, "player_backtest", None),
        ledger, teams=teams)
    written["player_notes"] = {
        (club, key): notes.player_notes(found, ledger)
        for club in teams
        for key, found in findings.player_findings_by_table(
            player_tables[club], club).items()}
    return written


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
