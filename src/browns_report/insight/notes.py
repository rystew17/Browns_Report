"""Turning findings into sentences.

Every sentence here is assembled from figures that are already on the page:
the same rank, the same rate, the same points-per-game the tables print. The
wording varies (`insight.voice`); the claim does not. Nothing is generated,
so the same game produces the same words forever, and a reader can check any
sentence against the table beside it.

Three kinds of note:

* **The game note** -- three short paragraphs: who these teams are, what
  decides the game, and what should temper it.
* **Unit notes** -- one sentence per matchup where an edge was called.
* **Player notes** -- one sentence for a carded player whose headline figure
  is far from his position's middle.
"""

from __future__ import annotations

from typing import Any

from browns_report.insight import voice
from browns_report.insight.findings import Finding
from browns_report.report import format as fmt


def _figure(finding: Finding) -> str:
    return fmt.value(finding.value, finding.kind_of_value)


def _phrase(label: str) -> str:
    """A metric label as it reads mid-sentence.

    Lower-casing the whole label turns "EPA per target" into "epa per target"
    and "CPOE" into "cpoe", so a label that opens on an acronym is left alone.
    """
    head = label.split(" ", 1)[0]
    if len(head) > 1 and head.isupper():
        return label
    return label[:1].lower() + label[1:]


def _worth_unsigned(matchup) -> str:
    """What a gap is worth, stated for whoever holds it.

    `fmt.worth` signs the figure to favor the offense, so a defense's edge
    prints negative -- "a mismatch for the TB defense, worth -7.5 pts/game",
    which reads as though the edge cost them. The sentence names the holder,
    so the figure beside it carries no sign.
    """
    return fmt.worth(matchup).replace(fmt.MINUS, "").replace("+", "")


def team_sentence(finding: Finding, *, avoid: list[str]) -> str:
    phrase = voice.describe_rank(finding.rank, subject=finding.subject,
                                 aspect=finding.aspect, avoid=avoid)
    if phrase:
        avoid.append(phrase)
    return (f"{finding.subject} is {phrase} in {_phrase(finding.label)} "
            f"({_figure(finding)}, {fmt.ordinal(finding.rank)}).")


def unit_sentence(finding: Finding, *, avoid: list[str]) -> str:
    matchup = finding.detail["matchup"]
    phrase = voice.describe_edge(finding.worth, subject=finding.subject,
                                 aspect=finding.aspect, avoid=avoid)
    if phrase:
        avoid.append(phrase)
    side = "offense" if matchup.edge == "offense" else "defense"
    holder = matchup.edge_team
    worth = _worth_unsigned(matchup)
    return (f"{_phrase(matchup.spec.title)}: {matchup.offense.team} "
            f"({fmt.ordinal(matchup.offense.rank)}) against {matchup.defense.team} "
            f"({fmt.ordinal(matchup.defense.rank)}) projects "
            f"{fmt.value(matchup.expectation, matchup.spec.kind)} against a league "
            f"{fmt.value(matchup.league, matchup.spec.kind)} — {phrase} for the "
            f"{holder} {side}, worth {worth}.")


def player_sentence(finding: Finding, *, avoid: list[str]) -> str:
    phrase = voice.describe_player(finding.percentile, subject=finding.subject,
                                   aspect=finding.aspect, avoid=avoid)
    if phrase:
        avoid.append(phrase)
    return (f"{finding.subject} is {phrase}: {_phrase(finding.label)} "
            f"{_figure(finding)}, {fmt.number(finding.percentile, 0)} percentile.")


def game_note(*, game, records, team_findings_by_club, matchup_findings,
              health, weighted_note: str) -> list[str]:
    """Three paragraphs, each built from figures the page also prints."""
    team, opponent = game.team, game.opponent
    parts: list[str] = []
    avoid: list[str] = []

    home_record = records.get(game.home)
    away_record = records.get(game.away)
    opening = (f"{game.away} ({away_record.label if away_record else '0-0'}) at "
               f"{game.home} ({home_record.label if home_record else '0-0'}), "
               f"week {game.week}.")
    for club in (team, opponent):
        findings = team_findings_by_club.get(club, [])
        if findings:
            opening += " " + team_sentence(findings[0], avoid=avoid)
    parts.append(opening)

    if matchup_findings:
        biggest = matchup_findings[0]
        # An em dash, not a colon: the unit sentence opens with its own
        # "passing game:" label, and "What decides it: passing game:" reads badly.
        decides = "What decides it — " + unit_sentence(biggest, avoid=avoid)
        if len(matchup_findings) > 1:
            second = matchup_findings[1]
            decides += " Behind it, " + unit_sentence(second, avoid=avoid)
        parts.append(decides)

    caveats = [weighted_note]
    hurt = []
    for club in (team, opponent):
        for unit in health.get(club, []):
            if unit.availability is not None and unit.availability < 0.9 and unit.missing:
                names = ", ".join(p.player for p in unit.missing[:2])
                # No verb: the unit labels run singular ("Quarterback") and
                # plural ("Receivers") alike, and "quarterback are at" reads badly.
                hurt.append(f"{club} {unit.label.lower()}, "
                            f"{fmt.pct(unit.availability)} available ({names} out)")
    if hurt:
        caveats.append("Short-handed: " + "; ".join(hurt) + ".")
    parts.append(" ".join(caveats))
    return parts


def unit_notes(matchup_findings) -> list[str]:
    avoid: list[str] = []
    return [unit_sentence(finding, avoid=avoid) for finding in matchup_findings]


def player_notes(findings) -> list[str]:
    avoid: list[str] = []
    return [player_sentence(finding, avoid=avoid) for finding in findings]
