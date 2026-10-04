"""Writing the slate's pages: one per game, and an index over the week.

The environment, the filters, the formatting and the stylesheet are the game
preview's, so the two reports cannot drift apart in how a figure is printed or
how a table behaves on a phone. What is new here is the choice of sections and
the prose that leads them, both assembled from rows the preview already
computes.

Each page is `{away}-at-{home}.html` beside an `index.html`, so the index
links to its games with relative hrefs and a whole week is one directory to
publish or to open from a phone.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from browns_report.insight import findings, notes, story, voice
from browns_report.report import branding
from browns_report.metrics import matchups
from browns_report.report import format as fmt
from browns_report.report import view
from browns_report.report.render_html import (_add_table_semantics, _git_sha,
                                              build_environment, matchup_play_rate)
from browns_report.slate import view as slate_view


def _brands(build):
    """Club colours and marks, read once and remembered on the build."""
    held = getattr(build, "_brands", None)
    if held is None:
        corpus = getattr(build, "corpus", None)
        held = branding.load(corpus) if corpus is not None else branding.load(None)
        build._brands = held
    return held


def _records(build) -> dict[str, str]:
    """Every club's record, as "3-0". The metrics layer computes these for the
    whole league, so any game's data carries all of them."""
    for page in build.games:
        table = getattr(page.data, "records", None) or {}
        if table:
            return {abbr: rec.label for abbr, rec in table.items()}
    return {}


def week_dir(output_dir: Path, *, season: int, week: int) -> Path:
    return Path(output_dir) / "slate" / f"{season}-wk{week:02d}"


def page_name(game) -> str:
    return f"{game.away}-at-{game.home}.html".lower()


def _notes(page, board, rows, played, health_found) -> dict:
    """The written blocks a condensed page carries.

    A subset of the preview's: the game, the matchups, the health and the two
    projection notes. The pages the slate leaves out take their prose with
    them. Nothing is generated; every figure in a sentence is one a table on
    the same page prints.
    """
    data, game = page.data, page.game
    teams = (game.away, game.home)
    ledger = voice.Ledger()

    game_note = [story.margin_sentence(rows, teams, data.records)]
    game_note += story.deciding([m for ms in board.values() for m in ms])
    brief = story.health_brief(health_found, teams)
    if brief:
        game_note.append(brief)
    sample = story.sample_story(played, teams, game.season)
    if sample:
        game_note.append(sample)

    return {
        "game_note": game_note,
        "unit_story": {offense: story.matchup_story(board[offense]) for offense in teams},
        "health_story": story.health_story(health_found, teams),
        "projection_note": notes.projection_note(data.projection, ledger),
        "player_projection_note": notes.player_projection_note(
            data.player_projections, data.player_backtest, ledger, teams=teams),
    }


def render_game(page, build, *, output_dir: Path) -> Path:
    """One game's condensed page."""
    data, game = page.data, page.game
    teams = (game.away, game.home)
    board = {offense: matchups.matchups_for(data.windows, offense, defense)
             for offense, defense in (teams, teams[::-1])}
    profile = view.profile_sections(data.windows, teams)
    rows = [row for _, groups in profile for _, group_rows in groups for row in group_rows]
    played = {club: len(data.windows["season"].games.get(club, [])) for club in teams}
    health_found = findings.health_findings(data.unit_health, teams)
    history_row = slate_view.game_row(data.game_history, game.game_id)

    env = build_environment()
    env.globals["worth_size"] = slate_view.worth_size
    html = env.get_template("slate_game.html").render(
        bundle=page.bundle, data=data, game=game,
        board=board,
        st_edge=matchups.special_teams_edge(data.windows, teams),
        worth_scale={offense: slate_view.worth_scale(rows) for offense, rows in board.items()},
        key_stats=view.rows_for(data.windows, teams, view.KEY_STATS),
        compare=slate_view.comparison(view.rows_for(data.windows, teams, view.KEY_STATS),
                                      teams, fmt.value),
        summary=view.rows_for(data.windows, teams, view.SUMMARY_METRICS),
        # The posted report, as the clubs published it, with the measured rate
        # a designation has actually meant.
        play_rate=lambda status, practice: matchup_play_rate(page.bundle, status, practice),
        injuries={club: slate_view.injuries_by_severity(data.injuries.get(club))
                  for club in teams},
        market=slate_view.market_lines(history_row, data.projection_detail),
        wind=(None if history_row is None else slate_view._number(history_row.get("wind"))),
        provenance=view.provenance_rows(page.bundle, build.provenance),
        brands=_brands(build), records=_records(build),
        warnings=list(page.bundle.warnings) + list(page.warnings),
        run_id=build.run_id,
        generated=fmt.stamp(datetime.now(timezone.utc)),
        git_sha=_git_sha(),
        **_notes(page, board, rows, played, health_found),
    )
    html = _add_table_semantics(html)
    path = week_dir(output_dir, season=build.season, week=build.week) / page_name(game)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def index_rows(build) -> list[dict]:
    """One row per game of the week, in kickoff order."""
    pages = {page.game.game_id: page for page in build.games}
    out = []
    for row in build.slate.games.itertuples():
        page = pages.get(row.game_id)
        # Finished *as of this build's cutoff*, not finished by now. The
        # schedule carries a score the moment a game ends, so reading it
        # directly put Sunday's results on a report rebuilt as of Saturday
        # morning, which is the one thing a rebuild may never do.
        scores = (getattr(row, "away_score", None), getattr(row, "home_score", None))
        played = (row.game_id in build.slate.finished_ids
                  and all(score == score and score is not None for score in scores))
        entry = {
            "game_id": row.game_id, "away": row.away_team, "home": row.home_team,
            "kickoff": row.kickoff_utc, "projected": page is not None,
            "href": page_name(page.game) if page is not None else "",
            # A game already played says what happened, which is more use than
            # the reason it has no projection.
            "note": (f"{row.away_team} {scores[0]:.0f}, {row.home_team} {scores[1]:.0f}"
                     if played else build.skipped.get(row.game_id, "no page")),
        }
        if page is not None:
            projection = page.data.projection
            market = projection.market_margin
            gap = (None if market is None else projection.margin - market)
            entry.update({
                "model_margin": projection.margin,
                "model_favorite": projection.favorite,
                "model_total": projection.total,
                "market_margin": market,
                "market_favorite": (None if market is None else
                                    (projection.home if market >= 0 else projection.away)),
                "market_total": projection.market_total,
                "win_probability": projection.win_probability,
                "gap": gap,
                # Which club the model likes more than the market does. Said
                # as a direction, never as a pick: the record on every page
                # shows this gap has not paid at a standard price.
                "model_side": (None if gap is None or abs(gap) < 0.05 else
                               (projection.home if gap > 0 else projection.away)),
            })
        out.append(entry)
    return out


def render_index(build, *, output_dir: Path) -> Path:
    html = build_environment().get_template("slate_index.html").render(
        build=build, rows=index_rows(build),
        brands=_brands(build), records=_records(build),
        generated=fmt.stamp(datetime.now(timezone.utc)), git_sha=_git_sha())
    html = _add_table_semantics(html)
    path = week_dir(output_dir, season=build.season, week=build.week) / "index.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def render_all(build, *, output_dir: Path) -> list[Path]:
    """Every page of the slate, index last so it never links to a missing page.

    A partial build leaves the index alone. `--game-id` exists for iterating on
    one page, and writing the index from two games replaces the week's own with
    one that says "no page" against the thirteen it did not build, while their
    pages sit beside it perfectly intact.
    """
    paths = []
    for page in build.games:
        try:
            paths.append(render_game(page, build, output_dir=output_dir))
        except Exception as exc:  # noqa: BLE001 -- one page never costs the week
            build.warnings.append(f"{page.game.game_id} did not render: "
                                  f"{type(exc).__name__}: {exc}")
            build.skipped[page.game.game_id] = "did not render"
    build.games = [p for p in build.games
                   if p.game.game_id not in build.skipped]
    if build.partial:
        build.warnings.append("partial build: the week's index was left as it was")
        return paths
    paths.append(render_index(build, output_dir=output_dir))
    return paths
