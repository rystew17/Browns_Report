"""Deciding what is worth saying, before anything is said.

Templating is the easy half. Anyone can write "CLE ranks 30th in EPA per play"
thirty times. The difficulty is *selection*: out of a hundred-odd figures about
a team, knowing which two matter this week. That judgment is the whole content
of a scouting note, and here it is explicit.

Three rules do the work.

**Significance is not magnitude.** A figure counts as a finding only when it is
far from the league by a stated distance -- a rank inside the top or bottom
`RANK_EDGE`, a matchup gap that clears its own threshold, a player percentile
past `PLAYER_EDGE` -- never because it is simply large.

**Scanning many figures and reporting the extreme reports noise.** With forty
metrics per team, something always looks remarkable. So each subject gets a
budget (`BUDGET`): findings are ranked by how far they sit from average and
only the top few survive. The metrics themselves are already shrunk toward
league average by sample size (`metrics.shrink`), so a rate built on two
red-zone trips cannot buy its way into a sentence.

**Distance is symmetric.** A team's best figure and its worst compete for the
same budget on equal terms, because leading the league is exactly as worth
saying as trailing it.

Every builder here takes finished figures -- `view.Row` objects, matchups,
health records -- and returns `Finding`s. Nothing in this module reads a data
frame or imports the view, which is what lets `view` quote its constants in
the glossary without a circular import.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

from browns_report.metrics.injuries import match_key

# A rank this close to either end is worth remarking on.
RANK_EDGE = 6
# A player percentile this far from the middle is worth remarking on. Set at
# the quartile: a note now sits under each position table rather than six
# lumped under a club, so the bar can cover the tables without crowding any.
PLAYER_EDGE = 75.0
# A unit holding less than this share of its usual snaps is worth remarking on.
HEALTH_EDGE = 0.95
# Games a club needs before a direction of travel means anything. Two windows
# of three, so the first three and the last three do not overlap: a "trend"
# built from overlapping windows is mostly the same games compared to itself.
MIN_TREND_GAMES = 6
# How much EPA per play must move before it is worth calling a trend.
TREND_EDGE = 0.04
# Findings kept per subject, by kind.
BUDGET = {
    "team": 3,
    "section": 2,
    "unit": 2,
    "player": 1,
    "special_teams": 2,
    "health": 3,
    "depth": 3,
    "projection": 3,
}


@dataclass(frozen=True)
class Finding:
    """One thing worth saying, with everything a sentence needs to say it."""

    subject: str          # "CLE", "CLE pass offense", a player's name
    kind: str             # which budget it draws on, and which note builds it
    aspect: str           # the metric or matchup key
    label: str            # how the figure is named in prose
    value: Any = None
    kind_of_value: str = "number"   # formatting kind
    scale: str = ""       # which `voice` scale words it
    band_value: Any = None          # what that scale reads; see `reading`
    rank: int | None = None
    teams: int | None = None
    percentile: float | None = None
    worth: float | None = None
    club: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def reading(self) -> Any:
        """The number the scale bands on.

        Explicit when given (availability, a special-teams margin); otherwise
        whichever of rank, percentile or worth this kind of finding carries.
        """
        if self.band_value is not None:
            return self.band_value
        for candidate in (self.rank, self.percentile, self.worth):
            if candidate is not None:
                return candidate
        return None

    @property
    def distance(self) -> float:
        """How far from ordinary this is, for ranking findings against each other."""
        if self.worth is not None:
            return abs(self.worth)
        if self.rank is not None and self.teams:
            middle = (self.teams + 1) / 2
            return abs(middle - self.rank) / middle * 10
        if self.percentile is not None:
            return abs(self.percentile - 50) / 5
        number = _finite(self.band_value)
        return 0.0 if number is None else abs(number)

    @property
    def flattering(self) -> bool:
        if self.rank is not None and self.teams:
            return self.rank <= self.teams / 2
        if self.percentile is not None:
            return self.percentile >= 50
        return bool(self.worth and self.worth > 0)


def _finite(value) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) or math.isinf(number) else number


def rank_and_trim(findings: list[Finding], kind: str, *,
                  per_subject: bool = False,
                  budget: int | None = None) -> list[Finding]:
    """Most remarkable first, then the budget applied.

    Ties break on the metric name and subject so the order never depends on
    which order the metrics happened to be computed in.
    """
    ordered = sorted(findings, key=lambda f: (-f.distance, f.aspect, f.subject))
    allowance = BUDGET[kind] if budget is None else budget
    if not per_subject:
        return ordered[:allowance]
    kept: list[Finding] = []
    seen: dict[str, int] = {}
    for finding in ordered:
        used = seen.get(finding.subject, 0)
        if used >= allowance:
            continue
        seen[finding.subject] = used + 1
        kept.append(finding)
    return kept


def _worst_first_per_club(findings: list[Finding], per_club: int, *,
                          ascending: bool = True) -> list[Finding]:
    """Order by the banded figure and keep at most `per_club` from each club.

    Without the cap, one ravaged team takes every line of the note and its
    opponent goes unmentioned, which is exactly the comparison a reader wants.
    """
    def key(finding: Finding):
        number = _finite(finding.band_value)
        number = (1.0 if ascending else 0.0) if number is None else number
        return (number if ascending else -number, finding.aspect, finding.subject)

    kept: list[Finding] = []
    seen: dict[str, int] = {}
    for finding in sorted(findings, key=key):
        used = seen.get(finding.club, 0)
        if used >= per_club:
            continue
        seen[finding.club] = used + 1
        kept.append(finding)
    return kept


# ---------------------------------------------------------------------------
# Team figures
# ---------------------------------------------------------------------------


def _row_findings(rows, team: str, *, window: str, edge: int, kind: str,
                  scale: str) -> list[Finding]:
    found = []
    for row in rows:
        cell = row.cells.get((window, team))
        if cell is None or cell.rank is None or cell.value is None:
            continue
        if cell.teams and (cell.rank <= edge or cell.rank > cell.teams - edge):
            found.append(Finding(subject=team, kind=kind, aspect=row.metric,
                                 label=row.label, value=cell.value,
                                 kind_of_value=row.kind, scale=scale,
                                 rank=cell.rank, teams=cell.teams, club=team))
    return found


def team_findings(rows, team: str, *, window: str = "blend",
                  edge: int = RANK_EDGE, budget: int | None = None) -> list[Finding]:
    """A team's figures that sit near either end of the league.

    `rows` are `view.Row` objects -- the same rows the tables print, so a
    sentence and its table can never disagree. `budget` is for callers that
    want the whole ranked list rather than the few a note will print.
    """
    return rank_and_trim(
        _row_findings(rows, team, window=window, edge=edge,
                      kind="team", scale="team_rank"), "team", budget=budget)


def contrasts(found: list[Finding], *, limit: int = 1) -> list[tuple[Finding, Finding]]:
    """A club's best figure set against its worst.

    The shape of a team is usually a contradiction -- it moves the ball and
    cannot finish drives, or it is aggressive on fourth down because it has to
    be. Either half alone is a fact; the two together are a read, which is why
    this is worth its own sentence rather than two.

    Both halves have to be findings in their own right, so a contrast can
    never manufacture drama out of a middling figure.
    """
    flattering = [f for f in found if f.flattering]
    unflattering = [f for f in found if not f.flattering]
    return [(good, bad) for good, bad in zip(flattering, unflattering)][:limit]


def section_findings(rows, teams: Iterable[str], *, window: str = "blend",
                     edge: int = RANK_EDGE, budget: int | None = None,
                     exclude: set[tuple[str, str]] | None = None) -> list[Finding]:
    """The same, for one section of the Team Profiles page.

    Both clubs compete for one budget here, so a section note reads as a
    comparison rather than as two lists side by side. `exclude` holds the
    (club, metric) pairs a contrast at the top of the page has already made,
    so the reader does not meet the same figure twice in adjacent lines.
    """
    spent = exclude or set()
    found: list[Finding] = []
    for team in teams:
        found.extend(f for f in _row_findings(rows, team, window=window, edge=edge,
                                              kind="section", scale="team_rank")
                     if (f.club, f.aspect) not in spent)
    return rank_and_trim(found, "section", budget=budget)


# Metrics a defense generates rather than gives up. Its half of a unit row is
# named "defensive sack rate", not "sack rate allowed".
DEFENSE_FORCES = frozenset({
    "sack_rate", "hit_or_sack_rate", "stuff_rate", "three_and_out_rate",
    "havoc_rate", "interception_rate", "takeaways_per_game", "sacks_per_game",
})


def g_lower(label: str) -> str:
    """Lower-case a label mid-phrase, keeping an opening acronym."""
    head = label.split(" ", 1)[0]
    return label if len(head) > 1 and head.isupper() else label[:1].lower() + label[1:]


def unit_stat_findings(unit_rows, offense: str, defense: str, *,
                       window: str = "blend", edge: int = RANK_EDGE,
                       budget: int | None = None) -> list[Finding]:
    """What stands out in one section of a unit page.

    A unit row carries the same metric twice -- what the offense does with it
    and what the defense it meets gives up -- so the defense's half is labelled
    "allowed". Without that the two produce identical sentences about opposite
    units, which is the bug `render_html._disambiguated` fixes for the profile
    rows.
    """
    found: list[Finding] = []
    for row in unit_rows:
        # A defense *allows* yards and EPA but *forces* sacks, stuffs and
        # three-and-outs; "CLE is 2nd in sack rate allowed" said the opposite
        # of what the figure means.
        forced = row.metric in DEFENSE_FORCES
        for team, cells, label in ((offense, row.offense, row.label),
                                   (defense, row.defense,
                                    f"defensive {g_lower(row.label)}" if forced
                                    else f"{row.label} allowed")):
            cell = cells.get(window)
            if cell is None or cell.rank is None or cell.value is None:
                continue
            if cell.teams and (cell.rank <= edge or cell.rank > cell.teams - edge):
                found.append(Finding(
                    subject=team, kind="section",
                    aspect=row.metric if team == offense else f"{row.metric}:defense",
                    label=label, value=cell.value,
                    kind_of_value=row.kind, scale="team_rank",
                    rank=cell.rank, teams=cell.teams, club=team))
    return rank_and_trim(found, "section", budget=budget)


def trend_findings(series: dict, teams: Iterable[str], *, label: str = "season",
                   rate: str = "epa_per_play", rolling: int = 3,
                   minimum: int = MIN_TREND_GAMES,
                   edge: float = TREND_EDGE) -> list[Finding]:
    """Which way a unit has been moving, once there are enough games to say.

    The last three games against the first three, each a properly summed ratio
    rather than a mean of per-game rates. The windows must not overlap, or a
    "trend" is largely the same games compared with themselves, which is why
    `minimum` is twice the rolling window.

    A defense improves by allowing less, so its change is flipped: positive
    always means a unit is getting better, whichever side it plays.
    """
    found: list[Finding] = []
    column = f"{rate}_rolling{rolling}"
    for team in teams:
        for side in ("offense", "defense"):
            frame = (series.get(team) or {}).get(f"{label}:{side}:{rate}")
            if frame is None or getattr(frame, "empty", True) or column not in frame:
                continue
            values = [v for v in frame[column].tolist() if _finite(v) is not None]
            if len(values) < minimum:
                continue
            first, last = float(values[rolling - 1]), float(values[-1])
            change = (last - first) if side == "offense" else (first - last)
            if abs(change) < edge:
                continue
            found.append(Finding(
                subject=f"{team} {side}", kind="section", aspect=f"trend:{side}",
                label=f"{rate} trend", value=last, kind_of_value="epa",
                scale="trend", band_value=change, club=team,
                detail={"side": side, "recent": last, "baseline": first,
                        "label": label, "team": team}))
    return found


# ---------------------------------------------------------------------------
# Unit matchups
# ---------------------------------------------------------------------------


def unit_findings(matchups) -> list[Finding]:
    """Unit matchups where an edge was actually called."""
    found = []
    for matchup in matchups:
        if matchup.edge not in ("offense", "defense"):
            continue
        worth = _finite(matchup.worth)
        if worth is None:
            # A rate matchup carries no points-per-game figure; its gap in
            # percentage points stands in, scaled so the two are comparable.
            worth = (_finite(matchup.delta) or 0.0) * 100 / 4
        found.append(Finding(
            subject=f"{matchup.offense.team} {matchup.spec.key}", kind="unit",
            aspect=matchup.spec.key, label=matchup.spec.title,
            value=matchup.expectation, kind_of_value=matchup.spec.kind,
            scale="edge", band_value=abs(worth), worth=worth,
            club=matchup.offense.team,
            detail={"matchup": matchup}))
    return sorted(found, key=lambda f: (-f.distance, f.aspect))


# ---------------------------------------------------------------------------
# Players
# ---------------------------------------------------------------------------


def player_findings(tables, team: str, *, edge: float = PLAYER_EDGE) -> list[Finding]:
    """Carded players whose headline figure is far from the position's middle."""
    found = []
    for table in tables:
        headline = table["headline_key"]
        kind = table["headline_kind"]
        for row in table["rows"]:
            percentile = _finite(row.get("percentile"))
            value = _finite(row["values"].get(headline))
            if percentile is None or value is None:
                continue
            if percentile >= edge or percentile <= 100 - edge:
                found.append(Finding(
                    subject=row["player"], kind="player", aspect=headline,
                    label=table["headline"], value=value, kind_of_value=kind,
                    scale="player", percentile=percentile, club=team,
                    detail={"unit": row["unit"], "team": team,
                            "table": table["key"], "title": table["title"],
                            "share": row.get("share"),
                            "status": row.get("status")}))
    return rank_and_trim(found, "player", per_subject=True)


def player_findings_by_table(tables, team: str, *, edge: float = PLAYER_EDGE,
                             per_table: int = 2) -> dict[str, list[Finding]]:
    """The same findings, grouped under the table each player sits in.

    Six sentences lumped under a club heading make the reader hunt for which
    table they are about; the same six under their own tables are read where
    the numbers are.
    """
    grouped: dict[str, list[Finding]] = {}
    for finding in player_findings(tables, team, edge=edge):
        key = finding.detail.get("table", "")
        bucket = grouped.setdefault(key, [])
        if len(bucket) < per_table:
            bucket.append(finding)
    return grouped


# ---------------------------------------------------------------------------
# Special teams
# ---------------------------------------------------------------------------

# The one special-teams row that is stated per game, so a margin scale can
# read it directly rather than through its rank.
PER_GAME_MARGIN = "st_oa_per_game"
# Games a club needs before one of its kicking phases is worth a sentence.
# Phase totals are raw -- never weighted, never shrunk -- so "1st in kick
# returns" off a single game is the noise the rest of this module refuses.
MIN_PHASE_GAMES = 4


def special_teams_findings(rows, teams: Iterable[str], *, window: str = "blend",
                           edge: int = RANK_EDGE) -> list[Finding]:
    """Special-teams figures at either end of the league, for both clubs.

    The all-phases margin is banded on its own value, because "a weapon" and
    "a leak" say more about a kicking game than "7th" does. Every other row is
    banded on its rank, whose units vary.
    """
    found: list[Finding] = []
    for team in teams:
        for row in rows:
            cell = row.cells.get((window, team))
            if cell is None or cell.rank is None or cell.value is None:
                continue
            per_game = row.metric == PER_GAME_MARGIN
            if not per_game and not (cell.teams and (
                    cell.rank <= edge or cell.rank > cell.teams - edge)):
                continue
            found.append(Finding(
                subject=team, kind="special_teams", aspect=row.metric,
                label=row.label, value=cell.value, kind_of_value=row.kind,
                scale="special_teams" if per_game else "unit_rank",
                band_value=cell.value if per_game else None,
                rank=cell.rank, teams=cell.teams, club=team,
                detail={"window": window}))
    return rank_and_trim(found, "special_teams", per_subject=True)


# ---------------------------------------------------------------------------
# Availability and the depth chart
# ---------------------------------------------------------------------------


def health_findings(unit_health: dict, teams: Iterable[str], *,
                    edge: float = HEALTH_EDGE) -> list[Finding]:
    """Units holding less than their usual snaps, worst first.

    A unit at full strength is not news; one at 70% is the single most useful
    thing the injury report says.
    """
    found: list[Finding] = []
    for team in teams:
        for unit in unit_health.get(team, []) or []:
            availability = _finite(unit.availability)
            if availability is None or availability >= edge:
                continue
            if not (unit.missing or unit.doubtful):
                continue
            found.append(Finding(
                subject=f"{team} {unit.label}", kind="health", aspect=unit.unit,
                label=unit.label, value=availability, kind_of_value="pct",
                scale="availability", band_value=availability, club=team,
                # Each man carries his own official designation and his
                # measured chance of playing. `UnitHealth.doubtful` is a
                # bucket meaning "uncertain", not the NFL status of the same
                # name, and printing the bucket called a Questionable player
                # doubtful -- which the injury report does not.
                detail={"unit": unit, "team": team,
                        "missing": [(p.player, p.status, p.probability)
                                    for p in unit.missing],
                        "doubtful": [(p.player, p.status, p.probability)
                                     for p in unit.doubtful]}))
    # Worst availability first, and capped per club so one ravaged team cannot
    # take every line and leave the opponent unmentioned.
    return _worst_first_per_club(found, BUDGET["health"])


# Below this chance of playing, a man's snap share says he is hurt, not that
# the chart drifted. It is set at the line `unit_health` uses to call a player
# anything other than fit, so a doubtful man is covered too: his share is
# light for a reason the health note gives two lines earlier.
SIDELINED_BELOW = 0.95


def depth_findings(depth_flags: dict, teams: Iterable[str],
                   unit_health: dict | None = None) -> list[Finding]:
    """Where a club's own depth chart and its snap counts disagree.

    Clubs publish depth charts and let them drift; snaps are what happened. The
    disagreement is worth a sentence in both directions -- a listed starter who
    barely plays, and a rotation player who is not listed first anywhere.

    A player the injury report has ruled out is left alone: his share is low
    because he is hurt, which the health note says two lines earlier, and
    calling it a chart discrepancy tells the reader something untrue.
    """
    found: list[Finding] = []
    for team in teams:
        frame = depth_flags.get(team)
        if frame is None or getattr(frame, "empty", True):
            continue
        sidelined = {match_key(player.player)
                     for unit in (unit_health or {}).get(team, []) or []
                     for player in unit.players
                     if player.probability < SIDELINED_BELOW}
        for row in frame.itertuples():
            share = _finite(getattr(row, "share", None))
            if share is None:
                continue
            # A kicker takes a small share of the special-teams unit's snaps by
            # definition, which is not the chart and the snaps disagreeing.
            if getattr(row, "unit", None) == "ST":
                continue
            if match_key(str(row.player)) in sidelined:
                continue
            found.append(Finding(
                subject=f"{team} {row.player}", kind="depth", aspect=str(row.player),
                label=str(getattr(row, "flag", "")), value=share,
                kind_of_value="pct", band_value=share, club=team,
                detail={"player": row.player, "unit": getattr(row, "unit", None),
                        "listed_rank": getattr(row, "listed_rank", None),
                        "flag": getattr(row, "flag", ""), "team": team}))
    # One line per player. A specialist listed first at two slots produced two
    # sentences about the same man, worded differently, in the same list.
    unique: dict[tuple[str, str], Finding] = {}
    for finding in found:
        key = (finding.club, str(finding.detail.get("player")))
        best = unique.get(key)
        if best is None or (_finite(finding.band_value) or 0.0) > (
                _finite(best.band_value) or 0.0):
            unique[key] = finding
    # The biggest snap shares first: a starter who plays 5% of the snaps and a
    # rotation player at 60% both matter, and both are about snaps.
    return _worst_first_per_club(list(unique.values()), BUDGET["depth"],
                                 ascending=False)
