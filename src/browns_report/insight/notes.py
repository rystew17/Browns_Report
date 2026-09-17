"""The projection and player-projection prose.

The rest of the written analysis -- who each team is, where their strengths
and weaknesses meet, who is missing -- is told by `insight.story`. What stays
here is the part that speaks for the models: what they project, what the market
says, how the model has done held out, and how far to trust a player median.
Every figure is one the page prints, so the prose and the tables cannot
disagree, and nothing is generated.
"""

from __future__ import annotations

from typing import Any, Iterable

from browns_report.insight import grammar as g
from browns_report.insight import voice
from browns_report.insight.story import city
from browns_report.insight.findings import BUDGET, Finding
from browns_report.report import format as fmt

def _render(bank: str, ledger: voice.Ledger, *, subject: str, aspect: str,
            fields: dict[str, Any]) -> str:
    """Fill one of a bank's templates and finish it as a sentence.

    `str.format` raises on a field a template wants and the caller did not
    supply, which is deliberate: a bank and its callers have to stay in step,
    and a test renders every template against every phrasing to prove they do.
    """
    first = ""
    for attempt in range(len(voice.TEMPLATES[bank])):
        template = ledger.template(bank, subject=subject,
                                   aspect=aspect if not attempt else f"{aspect}|{attempt}")
        sentence = g.sentence(template.format(**fields))
        first = first or sentence
        # A finite vocabulary cycles on a long page, so two findings can reach
        # the same band, wording and frame. Step to another frame rather than
        # print the same sentence twice.
        if ledger.remember(sentence):
            return sentence
    return first


# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------


# Which vocabulary each frame can take. A frame whose subject is the club
# needs adjectives; one whose subject is the metric needs noun phrases. Pairing
# them the other way produced "CLE is a real weakness in first downs per game".


def _points(value: float) -> str:
    """A margin in points, unsigned -- the sentence names who it favors."""
    return f"{abs(float(value)):.1f}"


def projection_note(projected, ledger: voice.Ledger) -> list[str]:
    """What the model says, what the market says, and how the model has done.

    Stage 7 fits the model; this only words it. The order is deliberate: the
    projection and the reasons for it (the driver sentences say "of that", so
    they must follow the margin they divide), then the disagreement with the
    close and how gaps that size have resolved, then the held-out record -- so
    the note closes on the evidence for how far to trust the number.
    """
    if projected is None:
        return []
    subject = f"{projected.away}@{projected.home}"
    parts: list[str] = []

    confidence = ledger.describe("confidence", projected.confidence,
                                 subject=subject, aspect="confidence")
    phrase = confidence or "the likelier side"
    headline = _render("projection", ledger, subject=subject, aspect="headline",
                       fields={
                           "favorite": city(projected.favorite),
                           "underdog": city(projected.underdog),
                           "margin": _points(projected.spread),
                           "confidence": fmt.pct(projected.confidence, 0),
                           "phrase": phrase,
                           "phrase_cap": phrase[:1].upper() + phrase[1:],
                       })
    line = [headline]
    # The driver sentences divide the margin ("2.0 points of that"), so they
    # sit straight after it; the total comes once the margin is explained.
    for driver in projected.leading_drivers[:BUDGET["projection"]]:
        team = city(projected.home if driver.points >= 0 else projected.away)
        line.append(_render("driver", ledger, subject=driver.label,
                            aspect="driver", fields={
                                "label": g.lower_first(driver.label),
                                "points": f"{_points(driver.points)} points",
                                "team": team,
                                "possessive": g.possessive(team),
                            }))
    if projected.total is not None:
        line.append(g.sentence(f"The total projects {projected.total:.1f}"))
    parts.append(g.join_sentences(line))

    gap = projected.market_gap
    if gap is not None:
        market_phrase = ledger.describe("market_gap", abs(gap), subject=subject,
                                        aspect="market") or "in line with the market"
        market = [_render("market", ledger, subject=subject, aspect="market",
                          fields={
                              "market": _spread_text(projected.market_margin,
                                                     projected.home, projected.away),
                              "model": _spread_text(projected.margin,
                                                    projected.home, projected.away),
                              "phrase": market_phrase,
                              "phrase_cap": market_phrase[:1].upper() + market_phrase[1:],
                          })]
        if projected.margin * projected.market_margin < 0:
            market.append(_render("market_sides", ledger, subject=subject,
                                  aspect="sides", fields={}))
        parts.append(g.join_sentences(market))

    record = getattr(projected, "disagreement", None)
    if gap is not None and record is not None:
        parts.append(disagreement_sentence(record, ledger, subject=subject))


    honesty = backtest_sentence(projected.backtest)
    if honesty:
        parts.append(honesty)
    return parts


def _spread_text(margin: float, home: str, away: str) -> str:
    """A margin as a club and a number: "TB by 8.5"."""
    club = city(home if margin >= 0 else away)
    return f"{club} by {_points(margin)}"


def backtest_sentence(backtest) -> str:
    """How the model has done, held out, against the closing line.

    The roadmap's bar is that a projection is measured against the close, so a
    projection with no record says so rather than going quiet: a number with no
    track record behind it is the one a reader most needs warning about. The
    comparison is stated precisely -- a model that trails the line is "worse
    than" it, not the softer "no better than".
    """
    if backtest is None:
        return g.sentence(
            "This projection has no held-out record yet, so read it as a "
            "description of the two teams rather than as a forecast")
    seasons = f"{backtest.seasons[0]}-{backtest.seasons[1]}"
    said = [f"Held out over {seasons}, across {g.count_of(backtest.games, 'game')}, "
            f"the model's margin was off by {backtest.margin_error:.1f} points on average"]
    if backtest.market_margin_error is not None:
        difference = backtest.margin_error - backtest.market_margin_error
        if abs(difference) < LEVEL_WITH:
            verdict = "roughly level with"
        elif difference > 0:
            verdict = "worse than"
        else:
            verdict = "better than"
        said.append(f"that was {verdict} the closing line's "
                    f"{backtest.market_margin_error:.1f}")
    return g.join_sentences(said)


# Within this many points of average error, a model and the line are level.
LEVEL_WITH = 0.05


def _band_text(low: float, high: float | None) -> str:
    def points(x: float) -> str:
        return f"{x:g}"
    if high is None:
        return f"{points(low)} or more points"
    if low == 0:
        return f"less than {points(high)} points"
    return f"{points(low)} to {points(high)} points"


def disagreement_sentence(record, ledger: voice.Ledger, *, subject: str) -> str:
    """How disagreements of this size with the market have resolved, held out."""
    if record.model_side_rate >= record.BREAK_EVEN:
        verdict = (f"above the {record.BREAK_EVEN:.1%} standard betting prices need, "
                   f"though on a sample this size that is not proof of anything")
    elif abs(record.model_side_rate - 0.5) < 0.03:
        verdict = f"a coin flip, short of the {record.BREAK_EVEN:.1%} standard betting prices need"
    else:
        verdict = f"short of the {record.BREAK_EVEN:.1%} standard betting prices need"
    return _render("disagreement", ledger, subject=subject, aspect="disagreement", fields={
        "band": _band_text(record.low, record.high),
        "rate": fmt.pct(record.model_side_rate),
        "games": g.count_of(record.games, "game"),
        "verdict": verdict,
    })


# ---------------------------------------------------------------------------
# Player projections
# ---------------------------------------------------------------------------

# The yardage a scorer's sentence quotes, by position.
SCORER_STAT = {"RB": "rushing_yards", "WR": "receiving_yards", "TE": "receiving_yards"}


def _yards(value: float) -> str:
    text = f"{value:.0f}"
    return "0" if text == "-0" else text


def player_projection_note(projections, backtest, ledger: voice.Ledger, *,
                           teams: tuple[str, str]) -> list[str]:
    """Each club's passer and likeliest scorer, then how far to trust them.

    Written from the projection objects the table prints, so the prose and the
    table cannot disagree. The held-out record closes the note, as it does the
    game note: a player's single game is mostly noise, and the reader meets
    that before acting on a median.
    """
    projections = list(projections or [])
    if not projections:
        return []
    parts: list[str] = []
    for club in teams:
        mine = [p for p in projections if p.team == club]
        said = []
        passer = next((p for p in mine if "passing_yards" in p.markets), None)
        if passer is not None:
            m = passer.markets["passing_yards"]
            said.append(_render("passer", ledger, subject=passer.player, aspect="passer",
                                fields={"player": passer.player,
                                        "possessive": g.possessive(passer.player),
                                        "median": _yards(m.median), "low": _yards(m.low),
                                        "high": _yards(m.high)}))
        scorers = [p for p in mine if p.touchdown is not None
                   and SCORER_STAT.get(p.position) in p.markets]
        if scorers:
            scorer = max(scorers, key=lambda p: p.touchdown)
            m = scorer.markets[SCORER_STAT[scorer.position]]
            said.append(_render("scorer", ledger, subject=scorer.player, aspect="scorer",
                                fields={"player": scorer.player, "club": city(club),
                                        "club_possessive": g.possessive(city(club)),
                                        "chance": fmt.pct(scorer.touchdown, 0),
                                        "stat": m.label.lower(),
                                        "stat_compound": m.label.lower().replace(" ", "-"),
                                        "median": _yards(m.median), "low": _yards(m.low),
                                        "high": _yards(m.high)}))
        if said:
            parts.append(g.join_sentences(said))

    # Only a real designation: "Unspecified" is a gap in the feed, not a status.
    uncertain = [f"{p.player} ({p.status.lower()})" for p in projections
                 if p.status and p.status.lower() in ("questionable", "doubtful")]
    if uncertain:
        verb = "is" if len(uncertain) == 1 else "are"
        parts.append(g.sentence(f"{g.oxford(uncertain)} {verb} projected as if active"))
    record = backtest_players_sentence(backtest)
    if record:
        parts.append(record)
        parts.append(g.sentence("A single game is mostly noise, and every range here is wide "
                                "for that reason"))
    return parts


def backtest_players_sentence(backtest) -> str:
    """The receiving-yards record, the market with the most games behind it."""
    if backtest is None:
        return g.sentence("These player figures have no held-out record yet, so read them "
                          "as a description of each role rather than as a forecast")
    scores = {m.market: m for m in backtest.markets}
    score = scores.get("receiving_yards") or next(iter(scores.values()), None)
    if score is None:
        return ""
    unit = "yards" if score.unit == "yards" else score.unit
    digits = 1 if score.unit == "yards" else 2
    return g.sentence(
        f"Held out over {backtest.first_season}-{backtest.last_season}, the "
        f"{score.label.lower().replace(' ', '-')} median missed by {score.error:.{digits}f} "
        f"{unit} a game, against {score.baseline_error:.{digits}f} for a player's recent average")
