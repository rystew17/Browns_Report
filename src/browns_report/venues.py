"""Stadium locations, keyed by nflverse `stadium_id`.

Used for one thing: choosing the National Weather Service forecast grid for a
kickoff. NWS grids are 2.5 km squares, so these coordinates only need to land
on the right square; they are not shown as figures.

NWS covers the United States only. International venues are listed with
`country` so the forecast step can say plainly that no forecast exists rather
than failing.

Roof type is deliberately not stored here. The schedule carries it per game,
and a retractable roof is a per-game fact (blank in the schedule until it is
decided), not a property of the building.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Venue:
    stadium_id: str
    name: str
    lat: float
    lon: float
    country: str = "USA"


VENUES: dict[str, Venue] = {v.stadium_id: v for v in (
    Venue("ATL97", "Mercedes-Benz Stadium", 33.7554, -84.4008),
    Venue("BAL00", "M&T Bank Stadium", 39.2780, -76.6227),
    Venue("BOS00", "Gillette Stadium", 42.0909, -71.2643),
    Venue("BUF00", "Highmark Stadium", 42.7738, -78.7870),
    Venue("CAR00", "Bank of America Stadium", 35.2258, -80.8528),
    Venue("CHI98", "Soldier Field", 41.8623, -87.6167),
    Venue("CIN00", "Paycor Stadium", 39.0955, -84.5161),
    Venue("CLE00", "Huntington Bank Field", 41.5061, -81.6995),
    Venue("DAL00", "AT&T Stadium", 32.7473, -97.0945),
    Venue("DEN00", "Empower Field at Mile High", 39.7439, -105.0201),
    Venue("DET00", "Ford Field", 42.3400, -83.0456),
    Venue("GNB00", "Lambeau Field", 44.5013, -88.0622),
    Venue("HOU00", "NRG Stadium", 29.6847, -95.4107),
    Venue("IND00", "Lucas Oil Stadium", 39.7601, -86.1639),
    Venue("JAX00", "EverBank Stadium", 30.3239, -81.6373),
    Venue("KAN00", "GEHA Field at Arrowhead Stadium", 39.0489, -94.4839),
    Venue("LAX01", "SoFi Stadium", 33.9535, -118.3392),
    Venue("MIA00", "Hard Rock Stadium", 25.9580, -80.2389),
    Venue("MIN01", "U.S. Bank Stadium", 44.9737, -93.2575),
    Venue("NAS00", "Nissan Stadium", 36.1665, -86.7713),
    Venue("NOR00", "Caesars Superdome", 29.9511, -90.0812),
    Venue("NYC01", "MetLife Stadium", 40.8135, -74.0745),
    Venue("PHI00", "Lincoln Financial Field", 39.9008, -75.1675),
    Venue("PHO00", "State Farm Stadium", 33.5276, -112.2626),
    Venue("PIT00", "Acrisure Stadium", 40.4468, -80.0158),
    Venue("SEA00", "Lumen Field", 47.5952, -122.3316),
    Venue("SFO01", "Levi's Stadium", 37.4030, -121.9700),
    Venue("TAM00", "Raymond James Stadium", 27.9759, -82.5033),
    Venue("VEG00", "Allegiant Stadium", 36.0909, -115.1833),
    Venue("WAS00", "Northwest Stadium", 38.9076, -76.8645),
    # International and neutral sites on the 2026 schedule. No NWS coverage.
    Venue("LON00", "Wembley Stadium", 51.5560, -0.2796, "GBR"),
    Venue("LON02", "Tottenham Hotspur Stadium", 51.6043, -0.0664, "GBR"),
    Venue("MAD01", "Santiago Bernabeu", 40.4531, -3.6883, "ESP"),
    Venue("MEL00", "Melbourne Cricket Ground", -37.8200, 144.9834, "AUS"),
    Venue("MEX00", "Estadio Banorte", 19.3029, -99.1505, "MEX"),
    Venue("MUN01", "Allianz Arena", 48.2188, 11.6247, "DEU"),
    Venue("PAR00", "Stade de France", 48.9245, 2.3602, "FRA"),
    Venue("RIO00", "Maracana", -22.9121, -43.2302, "BRA"),
)}

# Roof values that make weather irrelevant. Blank (undecided retractable) and
# "open" still get a forecast.
SEALED_ROOFS = frozenset({"dome", "closed"})


def forecast_applies(stadium_id: str | None, roof: str | None) -> bool:
    venue = VENUES.get(stadium_id or "")
    if venue is None or venue.country != "USA":
        return False
    return (roof or "").lower() not in SEALED_ROOFS
