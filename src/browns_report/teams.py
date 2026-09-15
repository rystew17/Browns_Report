"""The 32 clubs, as real-world constants.

Abbreviations follow nflverse, which is the join key for almost everything
("LA" for the Rams, not "LAR"). ESPN team ids are ESPN's own and are checked
against ESPN's core API by a network test.

Club sites are the NFL's shared club-site platform, whose `/team/injury-report/`
page carries the practice report day by day -- checked for all 32 on
2026-09-14: 30 served the table, Green Bay served a page with no table, and
Minnesota reset the connection.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Club:
    abbr: str
    name: str
    nickname: str
    site: str
    espn_id: int


CLUBS: tuple[Club, ...] = (
    Club("ARI", "Arizona Cardinals", "Cardinals", "www.azcardinals.com", 22),
    Club("ATL", "Atlanta Falcons", "Falcons", "www.atlantafalcons.com", 1),
    Club("BAL", "Baltimore Ravens", "Ravens", "www.baltimoreravens.com", 33),
    Club("BUF", "Buffalo Bills", "Bills", "www.buffalobills.com", 2),
    Club("CAR", "Carolina Panthers", "Panthers", "www.panthers.com", 29),
    Club("CHI", "Chicago Bears", "Bears", "www.chicagobears.com", 3),
    Club("CIN", "Cincinnati Bengals", "Bengals", "www.bengals.com", 4),
    Club("CLE", "Cleveland Browns", "Browns", "www.clevelandbrowns.com", 5),
    Club("DAL", "Dallas Cowboys", "Cowboys", "www.dallascowboys.com", 6),
    Club("DEN", "Denver Broncos", "Broncos", "www.denverbroncos.com", 7),
    Club("DET", "Detroit Lions", "Lions", "www.detroitlions.com", 8),
    Club("GB", "Green Bay Packers", "Packers", "www.packers.com", 9),
    Club("HOU", "Houston Texans", "Texans", "www.houstontexans.com", 34),
    Club("IND", "Indianapolis Colts", "Colts", "www.colts.com", 11),
    Club("JAX", "Jacksonville Jaguars", "Jaguars", "www.jaguars.com", 30),
    Club("KC", "Kansas City Chiefs", "Chiefs", "www.chiefs.com", 12),
    Club("LV", "Las Vegas Raiders", "Raiders", "www.raiders.com", 13),
    Club("LAC", "Los Angeles Chargers", "Chargers", "www.chargers.com", 24),
    Club("LA", "Los Angeles Rams", "Rams", "www.therams.com", 14),
    Club("MIA", "Miami Dolphins", "Dolphins", "www.miamidolphins.com", 15),
    Club("MIN", "Minnesota Vikings", "Vikings", "www.vikings.com", 16),
    Club("NE", "New England Patriots", "Patriots", "www.patriots.com", 17),
    Club("NO", "New Orleans Saints", "Saints", "www.neworleanssaints.com", 18),
    Club("NYG", "New York Giants", "Giants", "www.giants.com", 19),
    Club("NYJ", "New York Jets", "Jets", "www.newyorkjets.com", 20),
    Club("PHI", "Philadelphia Eagles", "Eagles", "www.philadelphiaeagles.com", 21),
    Club("PIT", "Pittsburgh Steelers", "Steelers", "www.steelers.com", 23),
    Club("SF", "San Francisco 49ers", "49ers", "www.49ers.com", 25),
    Club("SEA", "Seattle Seahawks", "Seahawks", "www.seahawks.com", 26),
    Club("TB", "Tampa Bay Buccaneers", "Buccaneers", "www.buccaneers.com", 27),
    Club("TEN", "Tennessee Titans", "Titans", "www.tennesseetitans.com", 10),
    Club("WAS", "Washington Commanders", "Commanders", "www.commanders.com", 28),
)

BY_ABBR = {club.abbr: club for club in CLUBS}
BY_NAME = {club.name.lower(): club for club in CLUBS}
BY_NICKNAME = {club.nickname.lower(): club for club in CLUBS}

# NFL.com, ESPN and the club sites print abbreviations of their own in places.
_ALIASES = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "LVR": "LV"}


def abbr_for(label: str) -> str | None:
    """Resolve a full name, nickname or abbreviation to the nflverse code."""
    text = label.strip()
    upper = _ALIASES.get(text.upper(), text.upper())
    if upper in BY_ABBR:
        return upper
    club = BY_NAME.get(text.lower()) or BY_NICKNAME.get(text.lower())
    return club.abbr if club else None
