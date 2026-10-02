"""The depth chart: who is listed where, what moved, and whether it is true.

Clubs publish depth charts and then let them drift, so the report treats one
as a claim to be checked rather than a fact:

* **Listed** -- the latest nflverse snapshot at or before the report's cutoff,
  one row per formation slot and rank.
* **Moved** -- the same team's snapshot from a week earlier, compared slot by
  slot: promoted, demoted, new to the chart, or removed from it.
* **Checked** -- against snaps actually played. A player listed first at his
  slot who is not among the unit's snap leaders is flagged, and so is the
  reverse. Snaps are what happened; the chart is what a club said.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from browns_report.ingest.boundaries import snapshot_at
from browns_report.metrics.injuries import match_key
from browns_report.metrics.units_map import unit_for_position, unit_for_slot

MOVEMENT_WINDOW = timedelta(days=7)

PROMOTED, DEMOTED, ADDED, REMOVED, UNCHANGED = (
    "promoted", "demoted", "new", "removed", "unchanged")


def listed(depth_history: pd.DataFrame, *, team: str, as_of: datetime) -> pd.DataFrame:
    """One row per slot and rank from the latest snapshot at or before `as_of`."""
    team_rows = depth_history[depth_history["team"] == team]
    if team_rows.empty:
        return pd.DataFrame(columns=["team", "slot", "slot_name", "rank", "player",
                                     "gsis_id", "espn_id", "unit", "formation"])
    snapshot = snapshot_at(team_rows, as_of=as_of)
    out = pd.DataFrame({
        "team": snapshot["team"],
        "formation": snapshot["pos_grp"],
        "slot": snapshot["pos_abb"],
        "slot_name": snapshot["pos_name"],
        "rank": snapshot["pos_rank"],
        "player": snapshot["player_name"],
        "gsis_id": snapshot["gsis_id"],
        "espn_id": snapshot["espn_id"],
    })
    out["unit"] = [unit_for_slot(slot) for slot in out["slot"]]
    # nflverse publishes chart rows with an ESPN id and no name: 980 of
    # 594,789 rows in 2026, across 22 clubs, Cleveland among them. Such a row
    # cannot be shown, matched to an injury report or given a card, and its
    # name is a float, so every later `match_key(name)` raises. Dropped here,
    # where the chart becomes rows, rather than guarded at each reader.
    named = out["player"].map(lambda value: isinstance(value, str) and value.strip() != "")
    out = out[named]
    return out.sort_values(["unit", "slot", "rank"]).reset_index(drop=True)


def movement(depth_history: pd.DataFrame, *, team: str, as_of: datetime,
             window: timedelta = MOVEMENT_WINDOW) -> pd.DataFrame:
    """What changed on the chart since `window` before the cutoff."""
    now = listed(depth_history, team=team, as_of=as_of)
    before = listed(depth_history, team=team, as_of=as_of - window)
    if now.empty:
        return pd.DataFrame(columns=["player", "slot", "rank", "was", "change"])

    previous = before.set_index(["slot", "player"])["rank"].to_dict() if not before.empty else {}
    previous_players = set(before["player"]) if not before.empty else set()

    rows = []
    for row in now.itertuples():
        was = previous.get((row.slot, row.player))
        if was is None:
            change = ADDED if row.player not in previous_players else PROMOTED
            if row.player in previous_players:
                # Same player, different slot: treat a move up the chart as a
                # promotion only if his new rank is better than the old best.
                best = min(r for (slot, player), r in previous.items() if player == row.player)
                change = PROMOTED if row.rank < best else DEMOTED
        elif row.rank < was:
            change = PROMOTED
        elif row.rank > was:
            change = DEMOTED
        else:
            change = UNCHANGED
        rows.append({"player": row.player, "slot": row.slot, "unit": row.unit,
                     "rank": row.rank, "was": was, "change": change})

    for row in before.itertuples():
        if row.player not in set(now["player"]):
            rows.append({"player": row.player, "slot": row.slot, "unit": row.unit,
                         "rank": None, "was": row.rank, "change": REMOVED})
    return pd.DataFrame(rows)


def changes_only(moves: pd.DataFrame) -> pd.DataFrame:
    return moves[moves["change"] != UNCHANGED].copy() if not moves.empty else moves


SIDE_UNITS = {
    "offense": ("QB", "RB", "WR", "TE", "OL"),
    "defense": ("DL", "LB", "CB", "S"),
    "special": ("ST",),
}


def snap_share(snaps: pd.DataFrame, *, team: str, game_ids, side: str) -> pd.DataFrame:
    """Each player's share of his unit's snaps over the given games.

    `side` picks which snap column counts: offense, defense or special teams.
    """
    column = {"offense": "offense_snaps", "defense": "defense_snaps",
              "special": "st_snaps"}[side]
    rows = snaps[(snaps["team"] == team) & snaps["game_id"].isin(set(game_ids))]
    if rows.empty:
        return pd.DataFrame(columns=["player", "pfr_player_id", "position", "unit",
                                     "snaps", "st_snaps", "share"])
    # Ask for the counted column once. On special teams it *is* `st_snaps`,
    # and requesting it twice leaves two columns named "snaps" after the
    # rename -- after which every reference to them is a frame, not a series.
    wanted = [column] if column == "st_snaps" else [column, "st_snaps"]
    totals = (rows.groupby(["player", "pfr_player_id", "position"])
              [wanted].sum().reset_index()
              .rename(columns={column: "snaps"}))
    if "st_snaps" not in totals.columns:
        totals["st_snaps"] = totals["snaps"]
    totals["unit"] = [unit_for_position(p) for p in totals["position"]]
    unit_totals = totals.groupby("unit")["snaps"].transform("sum")
    totals["share"] = totals["snaps"].where(unit_totals > 0) / unit_totals.where(unit_totals > 0)
    return totals.sort_values(["unit", "snaps"], ascending=[True, False]).reset_index(drop=True)


def unit_shares(snaps: pd.DataFrame, *, team: str, game_ids) -> pd.DataFrame:
    """Every unit's snap shares, each measured on the snaps that unit plays.

    An offensive lineman's weight comes from offensive snaps, a cornerback's
    from defensive snaps, a kicker's from special-teams snaps -- otherwise a
    defender would look like a bit-part player on offense's ledger.
    """
    frames = []
    for side, units in SIDE_UNITS.items():
        rows = snap_share(snaps, team=team, game_ids=game_ids, side=side)
        if not rows.empty:
            frames.append(rows[rows["unit"].isin(units)])
    if not frames:
        return pd.DataFrame(columns=["player", "pfr_player_id", "position", "unit",
                                     "snaps", "st_snaps", "share"])
    return pd.concat(frames, ignore_index=True)


# Roster statuses that mean a player has left the club. Injured reserve does
# not: a man on IR is still the club's, and counts against a unit as missing.
DEPARTED = frozenset({"CUT", "RET"})


def current_players(shares: pd.DataFrame, rosters: pd.DataFrame | None, *,
                    team: str) -> pd.DataFrame:
    """Snap shares for players still on the club.

    Last season's snap counts carry everyone who played last season. Before a
    club's first game those are the only shares there are, so a departed star
    kept his old weight: Myles Garrett, on the Rams' 2026 roster, was still 20%
    of Cleveland's defensive line, flagged as "not listed first anywhere" on a
    chart he is not on. Matched by PFR id where both sides carry one, by name
    otherwise. With no roster for the club, nothing is dropped.
    """
    if shares is None or shares.empty or rosters is None or rosters.empty:
        return shares
    club = rosters[rosters["team"] == team]
    if "status" in club.columns:
        club = club[~club["status"].isin(DEPARTED)]
    if club.empty:
        return shares
    ids = set(club["pfr_id"].dropna().astype(str)) if "pfr_id" in club.columns else set()
    names = {match_key(name) for name in club["full_name"].dropna()}
    keep = [
        (str(row.pfr_player_id) in ids if pd.notna(row.pfr_player_id) and ids else False)
        or match_key(row.player) in names
        for row in shares.itertuples()
    ]
    return shares[keep].reset_index(drop=True)


def blended_shares(current: pd.DataFrame | None, prior: pd.DataFrame | None,
                   prior_weight: float) -> pd.DataFrame:
    """Snap shares weighting this season against last, renormalized per unit.

    A player who has been hurt since the opener has no snaps this season, so
    weighting on this season alone makes his absence look free: the Browns
    read 100% available at every unit with two starters on injured reserve
    and a third ruled out. Last season's share stands in for the work he
    would be taking, on the same weighting the rest of the report uses.
    """
    columns = ["player", "pfr_player_id", "position", "unit", "share"]
    empty = pd.DataFrame(columns=columns)
    cur = (current if current is not None and not current.empty else empty)[columns]
    pri = (prior if prior is not None and not prior.empty else empty)[columns]
    if cur.empty and pri.empty:
        return empty

    merged = cur.merge(pri, on="player", how="outer", suffixes=("", "_prior"))
    for column in ("pfr_player_id", "position", "unit"):
        merged[column] = merged[column].fillna(merged[f"{column}_prior"])
    weight = float(prior_weight)
    merged["share"] = ((1 - weight) * merged["share"].fillna(0.0)
                       + weight * merged["share_prior"].fillna(0.0))
    merged = merged[merged["unit"].notna() & (merged["share"] > 0)]
    if merged.empty:
        return empty
    totals = merged.groupby("unit")["share"].transform("sum")
    merged["share"] = merged["share"].where(totals > 0) / totals.where(totals > 0)
    return (merged[columns].sort_values(["unit", "share"], ascending=[True, False])
            .reset_index(drop=True))


RELATIVE_STARTER = 0.6


def disagreements(listed_rows: pd.DataFrame, shares: pd.DataFrame,
                  *, relative: float = RELATIVE_STARTER) -> pd.DataFrame:
    """Where the chart and the snaps tell different stories.

    A share is of the *unit's* snaps, so what a starter's workload looks like
    depends on how many players the unit carries: a quarterback takes about 95%
    of his unit's snaps, while a cornerback in a four-man room takes about 30%
    of his while playing every down. A single threshold across all units
    therefore flagged every legitimate CB1 as a discrepancy, so each player is
    measured against the busiest player in his own unit instead.

    Two kinds, both worth seeing: a listed starter working well below what the
    unit's busiest player does, and a player who is not listed first anywhere
    yet out-snaps every listed starter in his unit.
    """
    columns = ["player", "unit", "listed_rank", "share", "flag"]
    if listed_rows.empty or shares.empty:
        return pd.DataFrame(columns=columns)

    share_by_player = shares.set_index("player")["share"].to_dict()
    unit_top = shares.groupby("unit")["share"].max().to_dict()
    starters = listed_rows[listed_rows["rank"] == 1]

    rows = []
    listed_best: dict[str, float] = {}
    for row in starters.itertuples():
        share = share_by_player.get(row.player)
        if share is None or pd.isna(share):
            continue
        listed_best[row.unit] = max(listed_best.get(row.unit, 0.0), float(share))
        top = unit_top.get(row.unit)
        if top and float(share) < relative * float(top):
            rows.append({"player": row.player, "unit": row.unit, "listed_rank": 1,
                         "share": float(share),
                         "flag": "listed first, played less"})

    listed_first = set(starters["player"])
    for row in shares.itertuples():
        share = row.share
        if share is None or pd.isna(share) or row.unit in (None, "ST"):
            continue
        if row.player in listed_first:
            continue
        # Out-snapping every listed starter in the unit is the disagreement;
        # merely taking a rotation share is not.
        if float(share) > listed_best.get(row.unit, float("inf")):
            rows.append({"player": row.player, "unit": row.unit, "listed_rank": None,
                         "share": float(share),
                         "flag": "played, not listed first"})
    return pd.DataFrame(rows, columns=columns)
