"""Which unit a player belongs to.

One mapping, used by the depth chart, the snap counts and the injury
read-out alike, so a player lands in exactly one unit wherever he is named.

Codes were taken from the live data rather than assumed: depth charts come in
`Base 4-3 D` and `Base 3-4 D` flavors (so both `LDT/RDT` and `NT`, both `MLB`
and `LILB/RILB`), and snap counts use their own vocabulary (`HB`, `OL`, `DB`).
"""

from __future__ import annotations

UNITS = ("QB", "RB", "WR", "TE", "OL", "DL", "LB", "CB", "S", "ST")

UNIT_LABELS = {
    "QB": "Quarterback", "RB": "Backfield", "WR": "Receivers", "TE": "Tight ends",
    "OL": "Offensive line", "DL": "Defensive line", "LB": "Linebackers",
    "CB": "Cornerbacks", "S": "Safeties", "ST": "Specialists",
}

OFFENSE_UNITS = ("QB", "RB", "WR", "TE", "OL")
DEFENSE_UNITS = ("DL", "LB", "CB", "S")

# Depth-chart slot code -> unit.
SLOT_UNITS = {
    "qb": "QB", "rb": "RB", "fb": "RB", "wr": "WR", "te": "TE",
    "lt": "OL", "lg": "OL", "c": "OL", "rg": "OL", "rt": "OL",
    "lde": "DL", "rde": "DL", "ldt": "DL", "rdt": "DL", "nt": "DL",
    "wlb": "LB", "mlb": "LB", "slb": "LB", "lilb": "LB", "rilb": "LB",
    "lcb": "CB", "rcb": "CB", "nb": "CB", "fs": "S", "ss": "S",
    "pk": "ST", "p": "ST", "ls": "ST", "h": "ST", "kr": "ST", "pr": "ST",
}

# Position code (snap counts, rosters, injury reports) -> unit.
POSITION_UNITS = {
    "QB": "QB",
    "RB": "RB", "HB": "RB", "FB": "RB",
    "WR": "WR", "TE": "TE",
    "T": "OL", "OT": "OL", "G": "OL", "C": "OL", "OL": "OL",
    "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL",
    "LB": "LB", "ILB": "LB", "OLB": "LB", "MLB": "LB", "EDGE": "LB",
    "CB": "CB", "DB": "CB",
    "S": "S", "SAF": "S", "FS": "S", "SS": "S",
    "K": "ST", "PK": "ST", "P": "ST", "LS": "ST",
}


# The order a depth chart is read in, not alphabetical.
SLOT_ORDER = (
    "qb", "rb", "fb", "wr", "te", "lt", "lg", "c", "rg", "rt",
    "lde", "ldt", "nt", "rdt", "rde", "wlb", "mlb", "lilb", "rilb", "slb",
    "lcb", "nb", "rcb", "fs", "ss",
    "pk", "p", "h", "ls", "kr", "pr",
)
SLOT_SIDE = {
    **{slot: "offense" for slot in ("qb", "rb", "fb", "wr", "te", "lt", "lg", "c", "rg", "rt")},
    **{slot: "defense" for slot in ("lde", "ldt", "nt", "rdt", "rde", "wlb", "mlb",
                                    "lilb", "rilb", "slb", "lcb", "nb", "rcb", "fs", "ss")},
    **{slot: "special" for slot in ("pk", "p", "h", "ls", "kr", "pr")},
}


def slot_order(slot: str | None) -> int:
    code = (slot or "").strip().lower()
    return SLOT_ORDER.index(code) if code in SLOT_ORDER else len(SLOT_ORDER)


def side_for_slot(slot: str | None) -> str | None:
    return SLOT_SIDE.get((slot or "").strip().lower())


def unit_for_slot(slot: str | None) -> str | None:
    return SLOT_UNITS.get((slot or "").strip().lower())


def unit_for_position(position: str | None) -> str | None:
    return POSITION_UNITS.get((position or "").strip().upper())
