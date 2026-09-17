"""The written analysis, as a story: what each team is good and bad at, and
where those collide.

The user's rule, 2026-09-17: story over random figures. The engine this
replaces ranked every figure near either end of the league and printed each
as its own line ("Two-minute EPA per play is a strength for TB: +0.212, 4th"),
which read as a list of disconnected numbers, and a "direction of travel" line
compared last season's first three games with its last three. Both are gone.

What this does instead:

* Every figure belongs to a **theme** a football reader already thinks in --
  scoring, throwing, running, protecting the quarterback, pass rush, turnovers,
  third down, red zone, penalties, special teams -- and is said in its own
  units ("18.3 points a game", "sacked on 9.9% of dropbacks") with its league
  rank in words. No bare EPA value is ever printed: an efficiency measure
  speaks through its rank, or through points a game.
* A theme is judged on its lead measure; its readable figure is shown only
  when that figure's own rank agrees, so a sentence can never say "can't throw
  the ball (7.4 yards an attempt, 11th)".
* Matchups are told as one side's strength or weakness meeting the other's,
  with who it favors and, where the model can say, what it is worth.
* No em dashes, by request: sentences use commas, colons and periods.

Every figure comes from the rows the tables print, so prose and tables agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from browns_report.insight import grammar as g
from browns_report.teams import BY_ABBR

WINDOW = "blend"
# A theme is a strength inside this many ranks of the top, a weakness inside
# this many of the bottom. Wider than a top-five cut, because a story needs
# enough material to say what a team is; narrower than halves, so "a strength"
# still means something.
STRONG_WITHIN = 8
# How many strengths and weaknesses a side's sentence may carry.
PER_SIDE = 2


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------

def city(abbr: str) -> str:
    """"Tampa Bay" from "Tampa Bay Buccaneers": how a game is talked about."""
    club = BY_ABBR.get(abbr)
    if club is None:
        return abbr
    name = club.name
    return name[: -len(club.nickname)].strip() if name.endswith(club.nickname) else name


def rank_words(rank: int | None, teams: int | None, *, full: bool = True) -> str:
    """"31st in the league" the first time a sentence ranks something; after
    that "29th", because "in the league" twice in one sentence reads as filler."""
    if rank is None or not teams:
        return ""
    if not full:
        return "last" if rank == teams else g.ordinal(rank)
    if rank == 1:
        return "best in the league"
    if rank == teams:
        return "worst in the league"
    return f"{g.ordinal(rank)} in the league"


def ranks(rank: int | None, teams: int | None, verb: str = "ranks", *, full: bool = True) -> str:
    """"ranks 31st in the league", or "is the league's worst" at either end."""
    if rank is None or not teams:
        return ""
    be = "is" if verb == "ranks" else verb
    if not full:
        return f"{be} last" if rank == teams else f"{verb} {g.ordinal(rank)}"
    if rank == 1:
        return f"{be} the league's best"
    if rank == teams:
        return f"{be} the league's worst"
    return f"{verb} {g.ordinal(rank)} in the league"


def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


# ---------------------------------------------------------------------------
# Themes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Theme:
    key: str
    side: str                     # offense, defense, other
    lead: tuple[str, str]         # (row source, metric) that judges the theme
    good: str                     # verb phrase, singular, for a strength
    bad: str                      # verb phrase, singular, for a weakness
    figure: tuple[str, str] | None = None   # readable row, when not the lead
    say: object = None            # value -> noun phrase in plain units


THEMES = (
    Theme("scoring", "offense", ("scoring", "points_per_game"),
          "puts points on the board", "struggles to score",
          say=lambda v: f"{v:.1f} points a game"),
    Theme("passing", "offense", ("offense", "epa_per_dropback"),
          "moves the ball through the air", "can't move the ball through the air",
          figure=("offense", "yards_per_attempt"), say=lambda v: f"{v:.1f} yards a pass attempt"),
    Theme("running", "offense", ("offense", "epa_per_designed_run"),
          "runs the ball well", "gets little out of its running game",
          figure=("offense", "yards_per_carry"), say=lambda v: f"{v:.1f} yards a carry"),
    Theme("protection", "offense", ("offense", "sack_rate"),
          "keeps its quarterback upright", "can't protect its quarterback",
          say=lambda v: f"sacked on {v * 100:.1f}% of dropbacks"),
    Theme("ball_security", "offense", ("offense", "giveaways_per_game"),
          "takes care of the football", "gives the ball away",
          say=lambda v: f"{v:.1f} giveaways a game"),
    Theme("third_down", "offense", ("offense", "third_down_rate"),
          "stays on the field on third down", "stalls on third down",
          say=lambda v: f"{_pct(v)} of third downs converted"),
    Theme("red_zone", "offense", ("drives_offense", "red_zone_td_rate"),
          "finishes drives in the red zone", "settles for less in the red zone",
          say=lambda v: f"touchdowns on {_pct(v)} of red-zone trips"),

    Theme("scoring_defense", "defense", ("scoring", "points_allowed_per_game"),
          "keeps opponents off the scoreboard", "gives up points",
          say=lambda v: f"{v:.1f} points allowed a game"),
    Theme("pass_defense", "defense", ("defense", "epa_per_dropback"),
          "shuts down the passing game", "gets thrown on",
          figure=("defense", "completion_rate"),
          say=lambda v: f"opponents complete {_pct(v)} of their passes"),
    Theme("run_defense", "defense", ("defense", "epa_per_designed_run"),
          "stops the run", "gets run on",
          figure=("defense", "rush_yards_per_game"),
          say=lambda v: f"{v:.0f} rushing yards allowed a game"),
    Theme("pass_rush", "defense", ("defense", "sack_rate"),
          "gets to the quarterback", "rarely gets to the quarterback",
          figure=("defense", "sacks_per_game"), say=lambda v: f"{v:.1f} sacks a game"),
    Theme("takeaways", "defense", ("defense", "giveaways_per_game"),
          "takes the ball away", "rarely forces turnovers",
          say=lambda v: f"{v:.1f} takeaways a game"),
    Theme("third_down_defense", "defense", ("defense", "third_down_rate"),
          "gets off the field on third down", "can't get off the field on third down",
          say=lambda v: f"opponents convert {_pct(v)} of third downs"),
    Theme("red_zone_defense", "defense", ("drives_defense", "red_zone_td_rate"),
          "holds up in the red zone", "gives up touchdowns in the red zone",
          say=lambda v: f"touchdowns allowed on {_pct(v)} of red-zone trips"),

    Theme("special_teams", "other", ("special_teams", "st_oa_per_game"),
          "wins on special teams", "loses ground on special teams",
          say=lambda v: (f"about {abs(v):.1f} points a game "
                         f"{'better' if v >= 0 else 'worse'} than an average unit")),
    Theme("discipline", "other", ("coaching", "penalties_per_game"),
          "plays clean", "hurts itself with penalties",
          say=lambda v: f"{v:.1f} penalties a game"),
)


@dataclass(frozen=True)
class Read:
    """One theme, read for one team."""
    theme: Theme
    team: str
    strong: bool
    rank: int
    teams: int
    figure: str      # the figure in plain units, or "" when none agrees
    figure_rank: int

    def clause(self, full: bool) -> str:
        """The parenthetical: figure and rank, in words."""
        if self.figure:
            return f"{self.figure}, {rank_words(self.figure_rank, self.teams, full=full)}"
        return rank_words(self.rank, self.teams, full=full)

    @property
    def phrase(self) -> str:
        return self.theme.good if self.strong else self.theme.bad

    @property
    def extremity(self) -> int:
        """How far toward its end of the league: 31 for 1st or for 32nd."""
        return self.teams - self.rank if self.strong else self.rank - 1


def _cells(rows) -> dict:
    """(source, metric) -> row, from the rows the profile tables print."""
    return {(row.source, row.metric): row for row in rows}


def _cell(row, team):
    return None if row is None else row.cells.get((WINDOW, team))


def reads(rows, team: str) -> list[Read]:
    """Every theme that is a clear strength or weakness for `team`."""
    by_key = _cells(rows)
    found = []
    for theme in THEMES:
        lead = _cell(by_key.get(theme.lead), team)
        if lead is None or lead.rank is None or not lead.teams or lead.value is None:
            continue
        strong = lead.rank <= STRONG_WITHIN
        weak = lead.rank > lead.teams - STRONG_WITHIN
        if not (strong or weak):
            continue
        figure, figure_rank = "", lead.rank
        shown = lead if theme.figure is None else _cell(by_key.get(theme.figure), team)
        if shown is not None and shown.value is not None and shown.rank is not None:
            third = lead.teams / 3
            agrees = shown.rank <= third if strong else shown.rank > lead.teams - third
            if agrees and theme.say is not None:
                figure, figure_rank = theme.say(shown.value), shown.rank
        found.append(Read(theme, team, strong, lead.rank, lead.teams, figure, figure_rank))
    return found


def _list(items: list[Read], *, first: bool = True) -> str:
    return g.oxford([f"{r.phrase} ({r.clause(full=first and i == 0)})"
                     for i, r in enumerate(items)])


def _side_sentence(opening: str, team_reads: list[Read]) -> str:
    strengths = sorted((r for r in team_reads if r.strong), key=lambda r: -r.extremity)[:PER_SIDE]
    weaknesses = sorted((r for r in team_reads if not r.strong), key=lambda r: -r.extremity)[:PER_SIDE]
    if not strengths and not weaknesses:
        return ""
    if strengths and weaknesses:
        lead, follow = ((weaknesses, strengths)
                        if weaknesses[0].extremity >= strengths[0].extremity
                        else (strengths, weaknesses))
        return g.sentence(f"{opening} {_list(lead)}, but it {_list(follow, first=False)}")
    return g.sentence(f"{opening} {_list(strengths or weaknesses)}")


def identity(rows, team: str) -> list[str]:
    """A team in a few sentences: its offense, its defense, and anything else
    that stands out."""
    name = city(team)
    team_reads = reads(rows, team)
    said = []
    offense = _side_sentence(f"On offense, {name}", [r for r in team_reads if r.theme.side == "offense"])
    defense = _side_sentence(f"On defense, {name}", [r for r in team_reads if r.theme.side == "defense"])
    other = _side_sentence(f"Beyond that, {name}", [r for r in team_reads if r.theme.side == "other"])
    said += [s for s in (offense, defense, other) if s]
    if not said:
        said.append(g.sentence(f"{name} sits in the middle of the league on nearly every measure, "
                               f"with no clear strength or weakness"))
    return said


def margin_sentence(rows, teams: Iterable[str], records) -> str:
    """Where each team stands, in the one figure everyone understands."""
    by_key = _cells(rows)
    row = by_key.get(("scoring", "point_differential_per_game"))
    parts = []
    for team in teams:
        cell = _cell(row, team)
        record = records.get(team) if records else None
        label = f"{city(team)} ({record.label})" if record else city(team)
        if cell is None or cell.value is None:
            parts.append(label)
            continue
        verb = "outscored opponents by" if cell.value >= 0 else "been outscored by"
        parts.append(f"{label} has {verb} {abs(cell.value):.1f} points a game, "
                     f"{rank_words(cell.rank, cell.teams, full=not parts)}")
    return g.sentence("; ".join(parts))


# ---------------------------------------------------------------------------
# Matchups: strength against weakness
# ---------------------------------------------------------------------------

GOOD_RANK = 10


def _quality(rank: int | None, teams: int) -> str:
    if rank is None:
        return "unknown"
    if rank <= GOOD_RANK:
        return "good"
    if rank > teams - GOOD_RANK:
        return "bad"
    return "middling"


def meeting(m) -> tuple[str, str]:
    """(what meets what, what it means) for one board matchup."""
    o, d = city(m.offense.team), city(m.defense.team)
    ro = rank_words(m.offense.rank, m.teams)
    rd = rank_words(m.defense.rank, m.teams, full=False)
    key = m.spec.key
    ov, dv = m.offense.value, m.defense.value
    if key == "pass":
        what = (f"When {o} throws, a passing game that {ranks(m.offense.rank, m.teams)} meets "
                f"a {d} pass defense that {ranks(m.defense.rank, m.teams, full=False)}")
    elif key == "run":
        what = (f"When {o} runs, a ground game that {ranks(m.offense.rank, m.teams)} meets "
                f"a {d} run defense that {ranks(m.defense.rank, m.teams, full=False)}")
    elif key == "protection":
        what = (f"{o}'s line, which lets its quarterback get hit or sacked on {_pct(ov)} of "
                f"dropbacks ({ro}), faces a {d} pass rush that gets there on {_pct(dv)} ({rd})")
    elif key == "explosive":
        what = (f"{o}'s big plays through the air ({_pct(ov)} of passes, {ro}) meet a {d} "
                f"defense that allows them on {_pct(dv)} ({rd})")
    elif key == "third_down":
        what = (f"On third down, {o} converts {_pct(ov)} ({ro}) and {d} allows "
                f"{_pct(dv)} ({rd})")
    elif key == "red_zone":
        what = (f"In the red zone, {o} scores touchdowns on {_pct(ov)} of trips ({ro}) and "
                f"{d} allows them on {_pct(dv)} ({rd})")
    else:
        what = f"{m.spec.title}: {o} is {ro} and {d} is {rd}"

    offense_q, defense_q = _quality(m.offense.rank, m.teams), _quality(m.defense.rank, m.teams)
    if m.edge in ("offense", "defense"):
        holder = o if m.edge == "offense" else d
        worth = f" by about {abs(m.worth):.1f} points a game" if m.worth is not None else ""
        meaning = f"That favors {holder}{worth}"
    elif offense_q == "bad" and defense_q == "bad":
        meaning = "Neither side is good at this, so something has to give"
    elif offense_q == "good" and defense_q == "good":
        meaning = "Strength meets strength here"
    else:
        meaning = "Neither side has a clear edge"
    return g.sentence(what), g.sentence(meaning)


def _ordered(matchups) -> list:
    decided = [m for m in matchups if m.edge in ("offense", "defense")]
    decided.sort(key=lambda m: -(abs(m.worth) if m.worth is not None else m.score))
    rest = [m for m in matchups if m.edge not in ("offense", "defense")]
    return decided + rest


def matchup_story(matchups) -> list[str]:
    """One paragraph per phase, the decisive meetings first."""
    return [" ".join(meeting(m)) for m in _ordered(matchups)]


PHASE_NOUNS = {
    "pass": ("passing game", "pass defense"),
    "run": ("running game", "run defense"),
    "protection": ("pass protection", "pass rush"),
    "explosive": ("big passing plays", "deep coverage"),
    "third_down": ("third-down offense", "third-down defense"),
    "red_zone": ("red-zone offense", "red-zone defense"),
}


def headline(m) -> str:
    """A deciding matchup in one line, for the game card: the unit pages tell
    the same meeting in full, and the page should not say it twice."""
    offense_noun, defense_noun = PHASE_NOUNS.get(m.spec.key, (m.spec.title, m.spec.title))
    o, d = city(m.offense.team), city(m.defense.team)
    holder = o if m.edge == "offense" else d
    worth = f", worth about {abs(m.worth):.1f} points a game to {holder}" if m.worth is not None \
        else f", an edge for {holder}"
    return (f"{o}'s {offense_noun} ({rank_words(m.offense.rank, m.teams)}) against "
            f"{d}'s {defense_noun} ({rank_words(m.defense.rank, m.teams, full=False)}){worth}")


def deciding(board_matchups, *, limit: int = 2) -> list[str]:
    """The meetings most likely to decide the game, across both directions."""
    decided = [m for m in board_matchups if m.edge in ("offense", "defense")]
    decided.sort(key=lambda m: -(abs(m.worth) if m.worth is not None else m.score * 0.8))
    if not decided:
        return []
    lines = [headline(m) for m in decided[:limit]]
    said = [g.sentence(f"The matchup most likely to decide it: {lines[0]}")]
    if len(lines) > 1:
        said.append(g.sentence(f"Close behind: {lines[1]}"))
    return [" ".join(said)]


# ---------------------------------------------------------------------------
# Who is missing, and the depth chart against who plays
# ---------------------------------------------------------------------------

POSITION = {"QB": "quarterback", "RB": "running back", "WR": "receiver", "TE": "tight end",
            "OL": "offensive lineman", "DL": "defensive lineman", "LB": "linebacker",
            "CB": "cornerback", "S": "safety", "ST": "specialist"}
GROUP = {"QB": "quarterbacks", "RB": "running backs", "WR": "receivers", "TE": "tight ends",
         "OL": "offensive line", "DL": "defensive line", "LB": "linebackers",
         "CB": "cornerbacks", "S": "safeties", "ST": "specialists"}
DESIGNATIONS = {"questionable", "doubtful"}
STATUS = {"injured reserve": "on injured reserve", "ir": "on injured reserve",
          "pup": "on the physically-unable-to-perform list",
          "nfi": "on the non-football-injury list"}


def _status(status, fallback: str) -> str:
    if g.missing(status) or not str(status).strip():
        return fallback
    raw = str(status).strip().lower()
    return STATUS.get(raw, raw)


PLURAL = {"QB": "quarterbacks", "RB": "running backs", "WR": "receivers", "TE": "tight ends",
          "OL": "offensive linemen", "DL": "defensive linemen", "LB": "linebackers",
          "CB": "cornerbacks", "S": "safeties", "ST": "specialists"}


def _people(findings_for_team):
    """(out, unsure) for one team: out as (unit, player, status, share lost),
    unsure grouped as (unit, status) -> ([players], chance)."""
    out, unsure = [], {}
    for finding in findings_for_team:
        unit = finding.detail["unit"]
        lost = 1 - float(finding.band_value)
        for player, status, _ in finding.detail.get("missing") or []:
            out.append((unit, player, _status(status, "out"), lost))
        for player, status, chance in finding.detail.get("doubtful") or []:
            word = str(status).strip().lower()
            # A player with no designation (the feed says "Unspecified") is not
            # uncertain: that is a gap in the report, not a status.
            if word in DESIGNATIONS:
                names, _ = unsure.setdefault((unit.unit, word), ([], chance))
                names.append(player)
    return out, unsure


def health_story(health_findings, teams: Iterable[str]) -> list[str]:
    """Who each team is without, what share of the position that is, and who
    is uncertain -- each designation explained once."""
    said = []
    for team in teams:
        out, unsure = _people([f for f in health_findings if f.club == team])
        name = city(team)
        for unit, player, status, lost in out:
            position = POSITION.get(unit.unit, g.lower_first(unit.label))
            group = g.possessive(GROUP.get(unit.unit, "unit"))
            said.append(g.sentence(f"{name} is without {position} {player} ({status}), about "
                                   f"{lost * 100:.0f}% of the {group} usual snaps"))
        for (unit_key, status), (players, chance) in unsure.items():
            many = len(players) > 1
            noun = PLURAL.get(unit_key, "players") if many else POSITION.get(unit_key, "player")
            said.append(g.sentence(
                f"{g.possessive(name)} {noun} {g.oxford(players)} {'are' if many else 'is'} "
                f"{status}; players listed {status} have played {chance * 100:.0f}% of the time"))
    if not said:
        said.append(g.sentence("Neither team is missing a player it normally relies on"))
    return said


def health_brief(health_findings, teams: Iterable[str]) -> str:
    """The same, in a line for the game card."""
    parts = []
    for team in teams:
        out, unsure = _people([f for f in health_findings if f.club == team])
        bits = []
        if out:
            bits.append("is without " + g.oxford([f"{POSITION.get(u.unit, 'a player')} {player}"
                                               for u, player, _, _ in out]))
        for (unit_key, status), (players, _) in unsure.items():
            count = len(players)
            noun = PLURAL.get(unit_key, "players") if count > 1 else POSITION.get(unit_key, "player")
            bits.append(f"has {g.number_word(count)} {noun} listed {status}")
        if bits:
            parts.append(f"{city(team)} {g.oxford(bits)}")
    return g.sentence("; ".join(parts)) if parts else ""


def depth_story(depth_findings) -> list[str]:
    """Where a club's own depth chart and its snaps disagree, one sentence per
    club for each direction."""
    by_team: dict[str, dict[bool, list]] = {}
    for finding in depth_findings:
        listed = finding.detail.get("listed_rank") == 1
        by_team.setdefault(finding.club, {}).setdefault(listed, []).append(finding)
    said = []
    for team, groups in by_team.items():
        name = city(team)
        listed = groups.get(True, [])
        if len(listed) == 1:
            f = listed[0]
            said.append(g.sentence(
                f"{g.possessive(name)} depth chart lists {f.detail.get('player')} first at "
                f"{POSITION.get(f.detail.get('unit'), 'his position')}, but he has played only "
                f"{_pct(float(f.band_value))} of the snaps there, so the chart overstates his role"))
        elif listed:
            who = g.oxford([f"{f.detail.get('player')} at "
                            f"{POSITION.get(f.detail.get('unit'), 'his position')} "
                            f"({_pct(float(f.band_value))} of the snaps)" for f in listed])
            said.append(g.sentence(
                f"{g.possessive(name)} depth chart lists {g.number_word(len(listed))} starters who "
                f"have barely played: {who}. The chart overstates their roles"))
        for f in groups.get(False, []):
            said.append(g.sentence(
                f"{f.detail.get('player')} is not listed first at "
                f"{POSITION.get(f.detail.get('unit'), 'his position')} for {name}, but he has "
                f"played {_pct(float(f.band_value))} of the snaps there, more than the listed starter"))
    return said


# ---------------------------------------------------------------------------
# Special teams
# ---------------------------------------------------------------------------

PHASES = {"fg_epa_oa": "field goals", "xp_epa_oa": "extra points", "punt_epa_oa": "punting",
          "punt_return_epa_oa": "punt returns", "kick_return_epa_oa": "kick returns",
          "kick_coverage_epa_oa": "kick coverage"}


def special_teams_story(st_rows, phase_rows, teams: Iterable[str], *, phase_window: str,
                        season: int) -> list[str]:
    teams = list(teams)
    by_key = _cells(st_rows)
    row = by_key.get(("special_teams", "st_oa_per_game"))
    cells = {team: _cell(row, team) for team in teams}
    said = []
    if all(c is not None and c.value is not None for c in cells.values()):
        ordered = sorted(teams, key=lambda t: -cells[t].value)
        top, other = ordered[0], ordered[1]
        tc, oc = cells[top], cells[other]

        def worth(c, full=True):
            direction = "better" if c.value >= 0 else "worse"
            return (f"about {abs(c.value):.1f} points a game {direction} than an average unit "
                    f"({rank_words(c.rank, c.teams, full=full)})")
        if tc.value - oc.value >= 1.0:
            said.append(g.sentence(f"Special teams favor {city(top)}: its units have been "
                                   f"{worth(tc)}, against {worth(oc, False)} for {city(other)}"))
        elif (tc.value >= 0) == (oc.value >= 0):
            direction = "better" if tc.value >= 0 else "worse"
            said.append(g.sentence(
                f"Special teams are close to even: both units have been {direction} than "
                f"average, {g.possessive(city(top))} by about {abs(tc.value):.1f} points a game "
                f"({rank_words(tc.rank, tc.teams)}) and {g.possessive(city(other))} by about "
                f"{abs(oc.value):.1f} ({rank_words(oc.rank, oc.teams, full=False)})"))
        else:
            said.append(g.sentence(f"Special teams are close to even: {city(top)} has been "
                                   f"{worth(tc)} and {city(other)} {worth(oc, False)}"))
    notable = []
    tense = "has been" if phase_window == "season" else "was"
    when = "this season" if phase_window == "season" else f"last season ({season - 1})"
    for phase_row in phase_rows:
        name = PHASES.get(phase_row.metric)
        if name is None:
            continue
        for team in teams:
            c = phase_row.cells.get((phase_window, team))
            if c is None or c.rank is None or not c.teams:
                continue
            if c.rank <= 3 or c.rank > c.teams - 3:
                gap = c.rank - 1 if c.rank <= 3 else c.teams - c.rank
                notable.append((gap, team, name, c.rank, c.teams))
    if notable:
        notable.sort(key=lambda item: item[0])
        told = [f"{city(team)}'s {name} {ranks(rank, teams_n, tense, full=i == 0)}"
                for i, (_, team, name, rank, teams_n) in enumerate(notable[:3])]
        said.append(g.sentence(f"By phase {when}, {g.oxford(told)}"))
    return said


# ---------------------------------------------------------------------------
# Players
# ---------------------------------------------------------------------------

HEADLINES = {
    "epa_per_dropback": ("quarterbacks", "efficient", "per dropback", None),
    "epa_per_target": ("receivers and tight ends", "efficient", "per target", None),
    "yards_per_carry": ("running backs", "productive", "per carry", lambda v: f"{v:.1f} yards a carry"),
}


def player_story(player_findings) -> list[str]:
    """A carded player whose production sits far from his position's middle."""
    said = []
    for finding in player_findings:
        spec = HEADLINES.get(finding.aspect)
        if spec is None or finding.percentile is None:
            continue
        group, quality, per, say = spec
        share = finding.detail.get("share")
        who = finding.subject
        if share is not None and share == share:
            who = f"{finding.subject}, on the field for {_pct(share)} of snaps,"
        figure = f"{say(finding.value)}, " if say and finding.value is not None else ""
        pct = round(finding.percentile)
        if pct >= 50:
            said.append(g.sentence(f"{who} has been among the more {quality} {group} {per} "
                                   f"({figure}better than {pct}% of them)"))
        else:
            said.append(g.sentence(f"{who} has been less {quality} {per} than most {group} "
                                   f"({figure}better than only {pct}% of them)"))
    return said


# ---------------------------------------------------------------------------
# The sample
# ---------------------------------------------------------------------------

def sample_story(played: dict[str, int], teams: Iterable[str], season: int) -> str:
    counts = [played.get(team, 0) for team in teams]
    if not any(counts):
        return g.sentence(f"Neither team has played in {season} yet, so every number here is "
                          f"last season's")
    if max(counts) < 4:
        games = min(counts)
        each = "one game" if games == 1 else f"{g.number_word(games)} games"
        return g.sentence(f"With only {each} played this season, these numbers still lean mostly "
                          f"on last season, and they will shift quickly")
    return ""
