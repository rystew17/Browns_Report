"""Turning findings into sentences.

Every sentence here is assembled from figures that are already on the page:
the same rank, the same rate, the same points-per-game the tables print. The
wording varies (`insight.voice`) and the mechanics are handled once
(`insight.grammar`); the claim does not change. Nothing is generated, so the
same game produces the same words forever, and a reader can check any sentence
against the table beside it.

One note builder per block of the report:

* **The game note** -- three paragraphs on the Matchup page: who these teams
  are, what decides the game, and what should temper it.
* **Section notes** -- what stands out in each block of Team Profiles.
* **Unit notes** -- one sentence per matchup where an edge was called.
* **Health and depth notes** -- which units are short-handed, and where a
  club's own chart disagrees with its snap counts.
* **Special-teams notes** -- the phases that are actually worth field position.
* **Player notes** -- a carded player whose headline figure is far from his
  position's middle.

A single `voice.Ledger` is threaded through all of them, so the page works
through its whole vocabulary before it repeats a phrasing anywhere.
"""

from __future__ import annotations

from typing import Any, Iterable

from browns_report.insight import grammar as g
from browns_report.insight import voice
from browns_report.insight.findings import BUDGET, Finding
from browns_report.metrics.units_map import UNIT_LABELS
from browns_report.report import format as fmt

# How a matchup reads as a prepositional phrase, so a sentence can say "on
# third down" rather than "in third down". Keyed by the matchup's own key.
MATCHUP_PREPOSITIONS = {
    "pass": "in the passing game",
    "run": "in the running game",
    "protection": "in protection",
    "explosive": "on explosive passes",
    "third_down": "on third down",
    "red_zone": "in the red zone",
}

# How a unit reads as a prepositional phrase. English does not use one
# preposition here: it is "at quarterback" but "in the backfield" and "on the
# offensive line", and "on the backfield" reached the page.
UNIT_PREPOSITIONS = {
    "QB": "at quarterback",
    "RB": "in the backfield",
    "WR": "at receiver",
    "TE": "at tight end",
    "OL": "on the offensive line",
    "DL": "on the defensive line",
    "LB": "at linebacker",
    "CB": "at cornerback",
    "S": "at safety",
    "ST": "on special teams",
}

# Special-teams rows named as a phase a sentence can use. The row labels are
# built for a table column ("Special teams over average, per game"), which
# reads badly as the subject of a sentence.
PHASE_NAMES = {
    "st_oa_per_game": "special teams",
    "fg_rate": "place-kicking",
    "xp_rate": "extra points",
    "punt_inside20_rate": "punt placement",
    "fg_epa_oa": "field goals",
    "xp_epa_oa": "extra points",
    "punt_epa_oa": "punting",
    "punt_return_epa_oa": "punt returns",
    "kick_return_epa_oa": "kick returns",
    "kick_coverage_epa_oa": "kick coverage",
}


def _figure(finding: Finding) -> str:
    return fmt.value(finding.value, finding.kind_of_value)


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
TEAM_FRAMES = {"team": "team_rank", "team_verdict": "team_verdict"}


def team_sentence(finding: Finding, ledger: voice.Ledger) -> str:
    bank = ledger.pick(tuple(TEAM_FRAMES), subject=finding.subject,
                       aspect=f"frame|{finding.aspect}")
    phrase = ledger.describe(TEAM_FRAMES[bank], finding.reading,
                             subject=finding.subject, aspect=finding.aspect)
    return _render(bank, ledger, subject=finding.subject, aspect=finding.aspect,
                   fields={
                       "subject": finding.subject,
                       "phrase": phrase or "notable",
                       "label": g.lower_first(finding.label),
                       "figure": _figure(finding),
                       "rank": g.ordinal(finding.rank),
                   })


def unit_sentence(finding: Finding, ledger: voice.Ledger) -> str:
    matchup = finding.detail["matchup"]
    phrase = ledger.describe("edge", abs(finding.worth or 0.0),
                             subject=finding.subject, aspect=finding.aspect)
    preposition = MATCHUP_PREPOSITIONS.get(
        matchup.spec.key, f"in {g.lower_first(matchup.spec.title)}")
    side = "offense" if matchup.edge == "offense" else "defense"
    return _render("unit_matchup", ledger, subject=finding.subject,
                   aspect=finding.aspect, fields={
                       "metric": matchup.spec.title,
                       "offense": matchup.offense.team,
                       "offense_rank": g.ordinal(matchup.offense.rank),
                       "defense": matchup.defense.team,
                       "defense_rank": g.ordinal(matchup.defense.rank),
                       "projection": fmt.value(matchup.expectation, matchup.spec.kind),
                       "league": fmt.value(matchup.league, matchup.spec.kind),
                       "phrase": phrase or "an edge",
                       "holder": matchup.edge_team,
                       "side": side,
                       "worth": fmt.worth_unsigned(matchup),
                       "preposition": preposition,
                       "preposition_cap": preposition[:1].upper() + preposition[1:],
                   })


def player_sentence(finding: Finding, ledger: voice.Ledger) -> str:
    phrase = ledger.describe("player", finding.percentile,
                             subject=finding.subject, aspect=finding.aspect)
    share = finding.detail.get("share")
    bank = "player_share" if share is not None and share == share else "player"
    return _render(bank, ledger, subject=finding.subject, aspect=finding.aspect,
                   fields={
                       "player": finding.subject,
                       "possessive": g.possessive(finding.subject),
                       "phrase": phrase or "notable",
                       "label": g.lower_first(finding.label),
                       "figure": _figure(finding),
                       "percentile": g.ordinal(round(finding.percentile or 0)),
                       "share": fmt.pct(share, 0),
                   })


# A designation as it reads after a player's name. Most stand alone; the list
# placements need a preposition, and "Dillon Gabriel injured reserve" does not
# read as English.
STATUS_PHRASES = {
    "out": "out",
    "doubtful": "doubtful",
    "questionable": "questionable",
    "injured reserve": "on injured reserve",
    "ir": "on injured reserve",
    "pup": "on the physically-unable-to-perform list",
    "nfi": "on the non-football-injury list",
    "suspended": "suspended",
}


def _designations(entries, *, fallback: str, with_chance: bool = False) -> list[str]:
    """Each man named with the designation the injury report gave him.

    The official status leads, because "doubtful" and "questionable" are
    different claims and the buckets `unit_health` sorts players into are not
    those words. The measured chance of playing rides along where it says
    something the label does not.
    """
    said = []
    for entry in entries or []:
        player, status, chance = entry
        # `status or fallback` is wrong here: a missing designation arrives
        # from the injury frame as NaN, and NaN is truthy, so the fallback
        # never fired and a float reached `.strip()`.
        raw = (fallback if g.missing(status) or not str(status).strip()
               else str(status)).strip().lower()
        word = STATUS_PHRASES.get(raw, raw)
        if with_chance and chance is not None:
            said.append(f"{player} {word} ({fmt.pct(chance, 0)} to play)")
        else:
            said.append(f"{player} {word}")
    return said


def health_sentence(finding: Finding, ledger: voice.Ledger) -> str:
    unit = finding.detail["unit"]
    club = finding.club
    phrase = ledger.describe("availability", finding.band_value,
                             subject=finding.subject, aspect=finding.aspect)
    label = g.lower_first(unit.label)
    out = _designations(finding.detail.get("missing"), fallback="out")
    uncertain = _designations(finding.detail.get("doubtful"), fallback="uncertain",
                              with_chance=True)
    who = [part for part in (g.oxford_capped(out, 2, noun="more") if out else "",
                             g.oxford_capped(uncertain, 2, noun="more") if uncertain else "")
           if part]
    return _render("health", ledger, subject=finding.subject, aspect=finding.aspect,
                   fields={
                       "club": club,
                       "possessive": g.possessive(club),
                       "unit": label,
                       "unit_cap": unit.label,
                       "preposition": UNIT_PREPOSITIONS.get(unit.unit, f"on the {label}"),
                       "verb": g.verb(unit.label, "is", "are"),
                       # A plural unit takes "their usual snaps", not "its".
                       "pronoun": g.verb(unit.label, "its", "their"),
                       "phrase": phrase or "short-handed",
                       "availability": fmt.pct(finding.band_value),
                       "names": g.oxford(who) or "nobody confirmed out",
                   })


def special_teams_sentence(finding: Finding, ledger: voice.Ledger, *,
                           season: int | None = None) -> str:
    phase = PHASE_NAMES.get(finding.aspect, g.lower_first(finding.label))
    phrase = ledger.describe(finding.scale or "unit_rank", finding.reading,
                             subject=finding.subject, aspect=finding.aspect)
    # Only the all-phases figure is a per-game margin over average; the rest
    # are rates, and saying "35.8% a game over average" of one was false.
    window = finding.detail.get("window", "blend")
    if finding.scale == "special_teams":
        bank = "special_teams_margin"
    elif window == "blend":
        bank = "special_teams_rate"
    else:
        # A raw phase total names the span it rests on, because it is neither
        # weighted across seasons nor shrunk by its own sample.
        bank = "special_teams_phase"
    closed = window == "prior"
    when = "this season" if window == "season" else (
        f"over {season - 1}" if closed and season else "")
    return _render(bank, ledger, subject=finding.subject,
                   aspect=finding.aspect, fields={
                       "club": finding.club,
                       "possessive": g.possessive(finding.club),
                       "phase": phase,
                       "phase_cap": phase[:1].upper() + phase[1:],
                       "when": when,
                       "when_cap": when[:1].upper() + when[1:],
                       # Agrees with the phase, never with the club ("TB are
                       # 3rd in special teams" was on the page), and takes the
                       # past tense for a season already finished ("Over 2025,
                       # JAX's kick coverage is 6th" was too).
                       "verb": (g.verb(phase, "was", "were") if closed
                                else g.verb(phase, "is", "are")),
                       "phrase": phrase or "unremarkable",
                       "figure": _figure(finding),
                       "rank": g.ordinal(finding.rank),
                   })


def depth_sentence(finding: Finding, ledger: voice.Ledger) -> str:
    detail = finding.detail
    listed_first = detail.get("listed_rank") == 1
    bank = "depth_listed" if listed_first else "depth_unlisted"
    unit = detail.get("unit")
    slot = g.lower_first(UNIT_LABELS.get(unit, unit or "the unit"))
    return _render(bank, ledger, subject=finding.subject, aspect=finding.aspect,
                   fields={
                       "club": finding.club,
                       "possessive": g.possessive(finding.club),
                       "player": detail.get("player", finding.subject),
                       "slot": slot,
                       "slot_cap": slot[:1].upper() + slot[1:],
                       "preposition": UNIT_PREPOSITIONS.get(unit, f"at {slot}"),
                       "share": fmt.pct(finding.band_value),
                   })


# ---------------------------------------------------------------------------
# Notes, one builder per block
# ---------------------------------------------------------------------------


def trend_sentence(finding: Finding, ledger: voice.Ledger, *, season: int) -> str:
    detail = finding.detail
    phrase = ledger.describe("trend", finding.band_value,
                             subject=finding.subject, aspect=finding.aspect)
    # "this season" while it is running; "over 2025" once the span is closed,
    # because a direction of travel from a finished season is a different
    # claim -- and a finished one takes the past tense.
    running = detail["label"] == "season"
    when = "this season" if running else f"over {season - 1}"
    side = detail["side"]
    return _render("trend", ledger, subject=finding.subject, aspect=finding.aspect,
                   fields={
                       "club": finding.club,
                       "possessive": g.possessive(finding.club),
                       "side": side,
                       "side_cap": side[:1].upper() + side[1:],
                       "verb": "is" if running else "was",
                       "phrase": phrase or "much as it was",
                       "recent": fmt.epa(detail["recent"]),
                       "baseline": fmt.epa(detail["baseline"]),
                       "when": when,
                       "when_cap": when[:1].upper() + when[1:],
                   })


def trend_notes(found, ledger: voice.Ledger, *, season: int) -> list[str]:
    return [trend_sentence(finding, ledger, season=season) for finding in found]


def contrast_note(pair, ledger: voice.Ledger) -> str:
    """A club's strength set against its weakness, in one breath.

    Joined rather than listed: "CLE is 5th in fourth-down aggression" and
    "CLE is 32nd in the red zone" are two facts, while the two against each
    other are the reason for the first.
    """
    strength, weakness = pair
    joiner = ledger.connective("but", subject=strength.subject)
    return g.join_sentences([team_sentence(strength, ledger),
                             f"{joiner}, {g.lower_first(team_sentence(weakness, ledger))}"])


def game_note(*, game, records, team_findings_by_club, matchup_findings,
              health_findings, sample_note: str, ledger: voice.Ledger) -> list[str]:
    """Three paragraphs, each built from figures the page also prints."""
    team, opponent = game.team, game.opponent
    parts: list[str] = []

    home = records.get(game.home)
    away = records.get(game.away)
    opening = [f"{game.away} ({away.label if away else '0-0'}) at "
               f"{game.home} ({home.label if home else '0-0'}), week {game.week}"]
    for club in (team, opponent):
        found = team_findings_by_club.get(club, [])
        if found:
            opening.append(team_sentence(found[0], ledger))
    parts.append(g.join_sentences(opening))

    if matchup_findings:
        lead = ledger.connective("lead", subject=str(game.week))
        # `g.lower_first` because these continue a sentence: "What decides
        # it — In the passing game" put a capital in the middle of one.
        decides = [f"{lead} — {g.lower_first(unit_sentence(matchup_findings[0], ledger))}"]
        if len(matchup_findings) > 1:
            nxt = ledger.connective("next", subject=str(game.week))
            decides.append(
                f"{nxt}, {g.lower_first(unit_sentence(matchup_findings[1], ledger))}")
        parts.append(g.join_sentences(decides))

    caveats = [sample_note]
    if health_findings:
        caveats.extend(health_sentence(f, ledger) for f in health_findings[:2])
    parts.append(g.join_sentences(caveats))
    return [p for p in parts if p]


def section_notes(findings_by_section, ledger: voice.Ledger) -> dict[str, list[str]]:
    """One short note per block of the Team Profiles page."""
    return {title: [team_sentence(f, ledger) for f in found]
            for title, found in findings_by_section.items() if found}


def unit_notes(matchup_findings, ledger: voice.Ledger) -> list[str]:
    return [unit_sentence(finding, ledger) for finding in matchup_findings]


def player_notes(findings, ledger: voice.Ledger) -> list[str]:
    return [player_sentence(finding, ledger) for finding in findings]


def health_notes(findings, ledger: voice.Ledger) -> list[str]:
    return [health_sentence(finding, ledger) for finding in findings]


def depth_notes(findings, ledger: voice.Ledger) -> list[str]:
    return [depth_sentence(finding, ledger) for finding in findings]


def special_teams_notes(findings, ledger: voice.Ledger, *,
                        season: int | None = None) -> list[str]:
    return [special_teams_sentence(finding, ledger, season=season)
            for finding in findings]


def sample_sentence(*, game, played: dict[str, int], teams: Iterable[str]) -> str:
    """How much season the weighted figures actually rest on.

    The page explains the blend itself; this says what it is a blend *of*,
    which is the part a reader needs in September.
    """
    clubs = list(teams)
    if not any(played.get(club, 0) for club in clubs):
        # Before either club has kicked off, every weighted figure is last
        # season's, and saying "CLE zero games and JAX zero games" buries that.
        return g.sentence(
            f"Read it against the sample: neither club has played in "
            f"{game.season} yet, so every weighted figure here is "
            f"{game.season - 1}")
    counted = g.oxford([f"{club} {g.count_of(played.get(club, 0), 'game')}"
                        for club in clubs])
    return g.sentence(
        f"Read it against the sample: {counted} into {game.season}, so "
        f"{game.season - 1} still carries weight in every weighted figure")


# ---------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------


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
                           "favorite": projected.favorite,
                           "underdog": projected.underdog,
                           "margin": _points(projected.spread),
                           "confidence": fmt.pct(projected.confidence, 0),
                           "phrase": phrase,
                           "phrase_cap": phrase[:1].upper() + phrase[1:],
                       })
    line = [headline]
    # The driver sentences divide the margin ("2.0 points of that"), so they
    # sit straight after it; the total comes once the margin is explained.
    for driver in projected.leading_drivers[:BUDGET["projection"]]:
        team = projected.home if driver.points >= 0 else projected.away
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
    club = home if margin >= 0 else away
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
                                fields={"player": scorer.player, "club": club,
                                        "club_possessive": g.possessive(club),
                                        "chance": fmt.pct(scorer.touchdown, 0),
                                        "stat": m.label.lower(),
                                        "stat_compound": m.label.lower().replace(" ", "-"),
                                        "median": _yards(m.median), "low": _yards(m.low),
                                        "high": _yards(m.high)}))
        if said:
            parts.append(g.join_sentences(said))

    uncertain = [f"{p.player} ({p.status.lower()})" for p in projections
                 if p.status and p.status not in ("Out", "Injured Reserve")]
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
