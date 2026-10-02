"""Taking the day's snapshots of sources that overwrite themselves.

Run on a schedule through the practice week (and by `build` whenever it is
building for a game that has not kicked off). Each source is captured
independently: one club site timing out costs that snapshot, not the others.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from browns_report.ingest import snapshots
from browns_report.ingest.game import GameContext
from browns_report.sources import espn, injury_reports
from browns_report.sources.http import Archiver
from browns_report.teams import BY_ABBR, abbr_for


def capture(
    snapshot_root: Path,
    archiver: Archiver,
    *,
    game: GameContext,
    taken_at: datetime | None = None,
    nfl_com: bool = True,
) -> list[str]:
    """Snapshot both club sites, NFL.com and both ESPN depth charts.

    Returns warnings for whatever could not be captured.

    `nfl_com` is False for every game after the first of a slate: that page is
    one league-wide table, so fetching it per game would ask for the same
    document sixteen times and keep only the last.
    """
    taken = taken_at or datetime.now(timezone.utc)
    warnings: list[str] = []

    for club in (game.team, game.opponent):
        try:
            result = injury_reports.fetch_club_site(archiver, club)
            html = result.text()
            snapshots.save(
                snapshot_root, kind="club_injuries", key=club, season=game.season,
                payload={"week_label": injury_reports.club_site_week(html),
                         "reports": injury_reports.parse_club_site(html)},
                sources=[result], taken_at=taken)
        except Exception as exc:  # noqa: BLE001 -- one source never costs the rest
            warnings.append(f"club site {club}: {type(exc).__name__}: {exc}")

    if nfl_com:
        try:
            result = injury_reports.fetch_nfl_com(archiver)
            html = result.text()
            snapshots.save(
                snapshot_root, kind="nfl_injuries", key="league", season=game.season,
                payload={"week": injury_reports.nfl_com_week(html),
                         "rows": injury_reports.parse_nfl_com(html)},
                sources=[result], taken_at=taken)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"NFL.com injuries: {type(exc).__name__}: {exc}")

    if game.espn_event_id:
        try:
            result = espn.game_summary(archiver, event_id=game.espn_event_id)
            rows = [{**row, "club": abbr_for(row.get("espn_team") or "")}
                    for row in espn.parse_summary_injuries(result.json())]
            # Keyed by the game, because these statuses cover one matchup and
            # the slate report captures a whole week in one run. The single
            # key this used to write ("game") meant each capture overwrote the
            # last one's, so a fourteen-game slate would leave one snapshot
            # and thirteen pages reading another game's injuries.
            snapshots.save(snapshot_root, kind="espn_injuries", key=game.game_id,
                           season=game.season, payload=rows, sources=[result],
                           taken_at=taken)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"ESPN injuries: {type(exc).__name__}: {exc}")

    for club in (game.team, game.opponent):
        try:
            result = espn.depth_chart(archiver, season=game.season,
                                      team_id=BY_ABBR[club].espn_id)
            snapshots.save(
                snapshot_root, kind="espn_depth", key=club, season=game.season,
                payload=espn.parse_depth_chart(result.json()),
                sources=[result], taken_at=taken)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"ESPN depth chart {club}: {type(exc).__name__}: {exc}")

    return warnings
