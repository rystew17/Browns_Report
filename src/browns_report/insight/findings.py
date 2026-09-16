"""Deciding what is worth saying, before anything is said.

Templating is the easy half. Anyone can write "CLE ranks 30th in EPA per
play" thirty times. The difficulty is *selection*: out of a hundred-odd
figures about a team, knowing which two matter this week. That judgment is
the whole content of a scouting note, and here it is explicit.

Two rules do the work.

**Significance is not magnitude.** A figure counts as a finding only when it
is far from the league by a stated distance -- a rank inside the top or
bottom `RANK_EDGE`, a matchup gap that clears its own threshold, a player
percentile past `PLAYER_EDGE` -- never because it is simply large.

**Scanning many figures and reporting the extreme reports noise.** With forty
metrics per team, something always looks remarkable. So each subject gets a
budget (`BUDGET`): the findings are ranked by how far they sit from average
and only the top few survive. The metrics themselves are already shrunk
toward league average by sample size (`metrics.shrink`), so a rate from two
red-zone trips cannot buy its way into a sentence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# A rank this close to either end is worth remarking on.
RANK_EDGE = 6
# A player percentile this far from the middle is worth remarking on.
PLAYER_EDGE = 80.0
# Findings kept per subject.
BUDGET = {"team": 3, "unit": 2, "player": 1}


@dataclass(frozen=True)
class Finding:
    subject: str          # "CLE", "CLE pass offense", a player's name
    kind: str             # "team", "unit", "player"
    aspect: str           # the metric or matchup key
    label: str            # how the figure is named in prose
    value: Any
    kind_of_value: str    # formatting kind
    rank: int | None = None
    teams: int | None = None
    percentile: float | None = None
    worth: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)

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
        return 0.0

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
    return None if math.isnan(number) else number


def team_findings(rows, team: str, *, window: str = "blend",
                  edge: int = RANK_EDGE) -> list[Finding]:
    """A team's figures that sit near either end of the league.

    `rows` are `view.Row` objects -- the same rows the tables print, so a
    sentence and its table can never disagree.
    """
    found = []
    for row in rows:
        cell = row.cells.get((window, team))
        if cell is None or cell.rank is None or cell.value is None:
            continue
        if cell.teams and (cell.rank <= edge or cell.rank > cell.teams - edge):
            found.append(Finding(subject=team, kind="team", aspect=row.metric,
                                 label=row.label, value=cell.value,
                                 kind_of_value=row.kind, rank=cell.rank,
                                 teams=cell.teams))
    return rank_and_trim(found, "team")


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
            worth=worth,
            detail={"matchup": matchup}))
    return sorted(found, key=lambda f: (-f.distance, f.aspect))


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
                    percentile=percentile,
                    detail={"unit": row["unit"], "team": team}))
    return rank_and_trim(found, "player", per_subject=True)


def rank_and_trim(findings: list[Finding], kind: str, *,
                  per_subject: bool = False) -> list[Finding]:
    """Most remarkable first, then the budget applied.

    Ties break on the metric name so the order never depends on which order
    the metrics happened to be computed in.
    """
    ordered = sorted(findings, key=lambda f: (-f.distance, f.aspect, f.subject))
    budget = BUDGET[kind]
    if not per_subject:
        return ordered[:budget]
    kept: list[Finding] = []
    seen: dict[str, int] = {}
    for finding in ordered:
        used = seen.get(finding.subject, 0)
        if used >= budget:
            continue
        seen[finding.subject] = used + 1
        kept.append(finding)
    return kept
