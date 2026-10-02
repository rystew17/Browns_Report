"""Player projections: passing, rushing and receiving yards, receptions, and
the chance of an anytime touchdown.

What the data said. Every figure is held out: each season from 2016 to 2025
projected by models fitted only on the seasons before it.

* A single player-game is mostly noise. A receiver's recent average misses his
  receiving yards by 21.9 a game; the model's median misses by 20.9. The gain
  over a recent average is 3-4% in every market (passing 3.3%, rushing 3.6%,
  receiving 4.2%, receptions 3.8%), and nothing here should be read as more
  certain than that.
* The largest single gain is aiming at the **median**, not the mean. Yardage
  is skewed right (one long catch drags the mean up), and an over/under line
  is a median by construction.
* Last game's snap share, the team's implied points and projected margin from
  this package's own game model (never the market; trailing teams throw more),
  and the opponent's yards allowed to the position each add a little. Usage
  times efficiency (share of team targets x team volume x yards per target)
  adds a little beside a recency-weighted average; neither beats the other.
* Linear quantile regression is calibrated out of sample. Receiving yards'
  10/25/50/75/90% lines held 10.6/25.2/49.4/74.8/90.4% of outcomes; passing,
  rushing and (jittered) receptions are as close. A player with one to three
  games is shrunk toward his position's output at his snap share.
* Touchdowns: a logistic fit on the player's recent scoring rate, red-zone
  (inside the 10) opportunities, touches, snap share and implied team points
  scores log-loss 0.526 against 0.553 for each position's base rate. Logs of
  the rates fixed an over-confident bottom decile; the top decile still runs
  about 4 points under what happened.

Box scores come from play-by-play; they reproduce nflverse's published weekly
player stats exactly for attempts, completions, targets, receptions, carries
and touchdowns, and for yards on all but laterals (99.7%). Who *played* comes
from snap counts, so a receiver on the field who drew no target is a zero,
not a missing row; snap counts start in 2013.

Every feature on a row is built from games before it (a shifted, recency-
weighted mean), and only finished games count, so a rebuilt report projects
what could have been projected then.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from browns_report.projections.cache import cache_key, stamp_matches

# Bump when a feature, market or fit changes, so a cached backtest is not
# served for a model that no longer exists.
MODEL_VERSION = 3
FIRST_SNAP_SEASON = 2013
FIRST_TEST_SEASON = 2016
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
INTERVAL = (0.1, 0.9)

# Recency spans, in games. Long carries the level, short the current form.
LONG_SPAN = 16
SHORT_SPAN = 4
SHARE_SPAN = 8
EFFICIENCY_SPAN = 32
SNAP_SPAN = 4
OPPONENT_SPAN = 16
OPPONENT_MIN_GAMES = 4
# Prior on a player's yards (or catches) per opportunity, in opportunities per
# game: a player with little history is pulled toward the position's rate.
EFFICIENCY_PRIOR = 3.0
# A player's level is pulled toward what his position produces at his snap
# share, weighted like this many games. Held out, 2 cut a one-to-three-game
# player's receiving-yard error from 21.0 to 20.4 and rushing from 18.8 to 18.1,
# and moved nothing for veterans; 4 and 8 were worse.
SHRINK_GAMES = 2.0
# Implied team points are centered here before scaling a player's level; the
# intercept absorbs any difference from the true league mean.
POINTS_CENTER = 22.0
MARGIN_SCALE = 7.0

SKILL_POSITIONS = ("QB", "RB", "FB", "WR", "TE")
POSITION_GROUP = {"FB": "RB"}

BOX_COLUMNS = [
    "game_id", "season", "season_type", "posteam", "yardline_100", "two_point_attempt",
    "pass_attempt", "rush_attempt", "sack", "complete_pass", "interception",
    "passer_player_id", "passing_yards", "receiver_player_id", "receiving_yards",
    "rusher_player_id", "rushing_yards", "pass_touchdown", "rush_touchdown",
    "td_player_id", "td_team", "touchdown",
]
STATS = ["attempts", "completions", "passing_yards", "passing_tds", "interceptions",
         "targets", "receptions", "receiving_yards", "carries", "rushing_yards",
         "receiving_tds", "rushing_tds", "rz_targets", "rz_carries"]
RED_ZONE = 10


@dataclass(frozen=True)
class Market:
    key: str
    label: str
    stat: str
    positions: tuple[str, ...]
    # Recent snap share a player needs to be projected: props are offered on
    # players with a role, and a fringe player's median is zero.
    min_share: float
    features: tuple[str, ...]
    unit: str = "yards"
    # A count (receptions) has quantiles that fall between whole numbers, and
    # fitted directly its 80% range held only 71% of outcomes. Discrete
    # markets are fitted on the count plus a uniform draw on [0, 1) (Machado
    # and Santos Silva), which makes the quantiles continuous and exact: the
    # count is at most k exactly when the jittered count is below k + 1.
    discrete: bool = False
    # Lowest value a quantile may take. Receiving yards below zero are rare
    # enough that a negative median is only a linear fit extrapolating; a
    # rushing floor, by contrast, pushed the 10th percentile off calibration.
    floor: float | None = None


MARKETS = (
    Market("passing_yards", "Passing yards", "passing_yards", ("QB",), 0.6,
           ("long", "short", "attempts_long", "snap_last", "points", "margin", "allow")),
    Market("rushing_yards", "Rushing yards", "rushing_yards", ("RB", "QB"), 0.4,
           ("long", "short", "volume", "snap_prior", "snap_last", "points_x", "margin_x",
            "allow_x", "is_qb")),
    Market("receiving_yards", "Receiving yards", "receiving_yards", ("WR", "TE", "RB"), 0.4,
           ("long", "short", "volume", "snap_prior", "snap_last", "points_x", "margin_x",
            "allow_x"), floor=0.0),
    Market("receptions", "Receptions", "receptions", ("WR", "TE", "RB"), 0.4,
           ("long", "short", "volume", "snap_prior", "snap_last", "points_x", "margin_x",
            "allow_x"), unit="receptions", discrete=True),
)
JITTER_SEED = 20260916
MARKETS_BY_KEY = {market.key: market for market in MARKETS}

TOUCHDOWN_POSITIONS = ("WR", "TE", "RB")
TOUCHDOWN_MIN_SHARE = 0.4
TOUCHDOWN_FEATURES = ("rate_logit", "red_zone_log", "touches_log", "snap_last", "points",
                      "is_rb", "is_te")

# Opportunity behind each yardage market's usage-times-efficiency figure.
VOLUME = {
    "rushing_yards": ("carries", "team_carries"),
    "receiving_yards": ("targets", "team_targets"),
    "receptions": ("targets", "team_targets"),
}
# What an opponent gives up to a position group, per game.
ALLOWED = {
    "passing_yards": "passing_yards",
    "rushing_yards": "rushing_yards",
    "receiving_yards": "receiving_yards",
    "receptions": "receptions",
}


# ---------------------------------------------------------------------------
# Box scores and appearances
# ---------------------------------------------------------------------------

def box_scores(pbp: pd.DataFrame) -> pd.DataFrame:
    """Each player's offensive box score per game, from play-by-play.

    Attempts exclude sacks, as the published stats do; two-point tries are
    excluded throughout. A touchdown is credited to `td_player_id` on an
    offensive passing or rushing score. Red-zone opportunities are targets and
    carries from the opponent's 10 or closer.
    """
    empty = pd.DataFrame(columns=["game_id", "team", "gsis_id", *STATS])
    if pbp.empty:
        return empty
    plays = pbp[pbp["season_type"].isin(["REG", "POST"]) & ~pbp["two_point_attempt"].eq(1)]
    passes = plays[plays["pass_attempt"].eq(1) & plays["sack"].eq(0)
                   & plays["passer_player_id"].notna()]
    frames = []
    frames.append(passes.groupby(["game_id", "posteam", "passer_player_id"]).agg(
        attempts=("pass_attempt", "sum"), completions=("complete_pass", "sum"),
        passing_yards=("passing_yards", "sum"), passing_tds=("pass_touchdown", "sum"),
        interceptions=("interception", "sum")))
    targeted = passes[passes["receiver_player_id"].notna()]
    frames.append(targeted.groupby(["game_id", "posteam", "receiver_player_id"]).agg(
        targets=("pass_attempt", "sum"), receptions=("complete_pass", "sum"),
        receiving_yards=("receiving_yards", "sum")))
    runs = plays[plays["rush_attempt"].eq(1) & plays["rusher_player_id"].notna()]
    frames.append(runs.groupby(["game_id", "posteam", "rusher_player_id"]).agg(
        carries=("rush_attempt", "sum"), rushing_yards=("rushing_yards", "sum")))
    scores = plays[plays["touchdown"].eq(1) & plays["td_team"].eq(plays["posteam"])
                   & plays["td_player_id"].notna()]
    frames.append(scores[scores["pass_touchdown"].eq(1)]
                  .groupby(["game_id", "posteam", "td_player_id"]).size().rename("receiving_tds")
                  .to_frame())
    frames.append(scores[scores["rush_touchdown"].eq(1)]
                  .groupby(["game_id", "posteam", "td_player_id"]).size().rename("rushing_tds")
                  .to_frame())
    near = plays["yardline_100"].le(RED_ZONE)
    frames.append(targeted[near.reindex(targeted.index, fill_value=False)]
                  .groupby(["game_id", "posteam", "receiver_player_id"]).size()
                  .rename("rz_targets").to_frame())
    frames.append(runs[near.reindex(runs.index, fill_value=False)]
                  .groupby(["game_id", "posteam", "rusher_player_id"]).size()
                  .rename("rz_carries").to_frame())
    for frame in frames:
        frame.index = frame.index.set_names(["game_id", "team", "gsis_id"])
    box = pd.concat(frames, axis=1).fillna(0).reset_index()
    for column in STATS:
        if column not in box.columns:
            box[column] = 0.0
    return box[["game_id", "team", "gsis_id", *STATS]]


def appearances(snaps: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Who played on offense, per game, keyed by GSIS id.

    Snap counts carry PFR ids; the nflverse player table maps them. A row
    whose id does not map (about 0.2% a season, mostly late signings) is
    dropped rather than guessed by name.
    """
    columns = ["game_id", "season", "week", "team", "opponent", "gsis_id", "player",
               "position", "offense_pct"]
    if snaps is None or snaps.empty:
        return pd.DataFrame(columns=columns)
    played = snaps[snaps["position"].isin(SKILL_POSITIONS) & snaps["offense_snaps"].gt(0)]
    crosswalk = (players.dropna(subset=["pfr_id", "gsis_id"])
                 .drop_duplicates("pfr_id")[["pfr_id", "gsis_id"]])
    played = played.merge(crosswalk, left_on="pfr_player_id", right_on="pfr_id", how="inner")
    return played[columns].drop_duplicates(["game_id", "gsis_id"]).reset_index(drop=True)


def player_games(box: pd.DataFrame, played: pd.DataFrame,
                 finished_ids: set[str]) -> pd.DataFrame:
    """One row per player per finished game he played, stats zero-filled."""
    played = played[played["game_id"].isin(finished_ids)]
    rows = played.merge(box.drop(columns=["team"]), on=["game_id", "gsis_id"], how="left")
    rows[STATS] = rows[STATS].fillna(0.0)
    rows["position_group"] = rows["position"].replace(POSITION_GROUP)
    return rows


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def _prior_mean(frame: pd.DataFrame, by: str | list[str], column: str, span: int,
                min_periods: int = 1) -> pd.Series:
    """A recency-weighted mean of the games *before* each row, per group."""
    keys = [by] if isinstance(by, str) else by
    shifted = frame.groupby(keys, sort=False)[column].shift(1)
    grouped = shifted.groupby([frame[k] for k in keys], sort=False)
    means = grouped.ewm(span=span, min_periods=min_periods).mean()
    return means.reset_index(level=list(range(len(keys))), drop=True).reindex(frame.index)


def _last(frame: pd.DataFrame, by: str, column: str) -> pd.Series:
    return frame.groupby(by, sort=False)[column].shift(1)


@dataclass(frozen=True)
class Candidate:
    """A player to project, and the game he is projected in.

    `game_id` may be blank when only one game is being projected, which is how
    the single-game build names its candidates.
    """
    gsis_id: str
    player: str
    team: str
    position: str
    status: str | None = None
    game_id: str = ""


def _planned(target: dict | None, targets, candidates) -> list[tuple[dict, list[Candidate]]]:
    """Each target game paired with its candidates, for one game or a slate.

    A candidate names its game through `game_id`; with a single target it may
    leave it blank, which is how the Browns build still calls this.
    """
    games = [dict(g) for g in (list(targets) or ([target] if target is not None else []))]
    if not games or not candidates:
        return []
    by_game: dict[str, list[Candidate]] = {}
    for candidate in candidates:
        key = candidate.game_id
        if not key:
            if len(games) > 1:
                raise ValueError(f"{candidate.player} does not name which game to project")
            key = games[0]["game_id"]
        by_game.setdefault(key, []).append(candidate)
    unknown = set(by_game) - {g["game_id"] for g in games}
    if unknown:
        raise ValueError(f"candidates name games that are not targets: {sorted(unknown)}")
    return [(g, by_game[g["game_id"]]) for g in games if g["game_id"] in by_game]


def feature_frame(rows: pd.DataFrame, context: pd.DataFrame, *,
                  target: dict | None = None,
                  targets: list[dict] = (),
                  candidates: list[Candidate] = ()) -> pd.DataFrame:
    """Every modelling feature, for history and (optionally) games to project.

    `context` holds each game's projected margin and total from the game
    model, held out for history. `target` names one game to project
    (game_id, season, week, home_team, away_team), or `targets` names several
    for a slate; their candidates are appended as rows with no result, so they
    take their features by exactly the same shifted means as every training
    row.

    A slate passes every game of the week at once. The rolling means are
    computed over the whole frame in one pass, and each target row still reads
    only rows before its own game, so a player's features are the same whether
    his game arrived alone or beside thirteen others.
    """
    plan = _planned(target, targets, candidates)
    frame = rows.copy()
    frame["target"] = False
    if plan:
        extra = pd.DataFrame([{
            "game_id": game["game_id"], "season": game["season"], "week": game["week"],
            "team": c.team,
            "opponent": game["away_team"] if c.team == game["home_team"] else game["home_team"],
            "gsis_id": c.gsis_id, "player": c.player, "position": c.position,
            "position_group": POSITION_GROUP.get(c.position, c.position),
            "offense_pct": np.nan, "target": True,
        } for game, chosen in plan for c in chosen])
        for column in STATS:
            extra[column] = np.nan
        frame = pd.concat([frame, extra], ignore_index=True)
    frame["order"] = frame["season"].astype(int) * 100 + frame["week"].astype(int)
    frame = frame.sort_values(["gsis_id", "order"], kind="mergesort").reset_index(drop=True)

    # Team volume and opponent allowances come from finished rows only, with
    # one empty row per club in a target game so its figures are prior means.
    done = frame[~frame["target"]]
    team_games = (done.groupby(["game_id", "team", "order"], sort=False)
                  .agg(team_targets=("targets", "sum"), team_carries=("carries", "sum"))
                  .reset_index())
    allowed = (done.groupby(["game_id", "opponent", "position_group", "order"], sort=False)
               [list(ALLOWED.values())].sum().reset_index())
    if plan:
        groups = sorted(set(frame["position_group"].dropna()))
        pads, allowed_pads = [], []
        for game, _ in plan:
            clubs = [game["home_team"], game["away_team"]]
            order = int(game["season"]) * 100 + int(game["week"])
            pads.append(pd.DataFrame({"game_id": game["game_id"], "team": clubs,
                                      "order": order}))
            allowed_pads += [{"game_id": game["game_id"], "opponent": club,
                              "position_group": group, "order": order}
                             for club in clubs for group in groups]
        team_games = pd.concat([team_games, *pads], ignore_index=True)
        allowed = pd.concat([allowed, pd.DataFrame(allowed_pads)], ignore_index=True)

    team_games = team_games.sort_values(["team", "order"], kind="mergesort").reset_index(drop=True)
    for column in ("team_targets", "team_carries"):
        team_games[f"{column}_prior"] = _prior_mean(team_games, "team", column, LONG_SPAN)
    frame = frame.merge(team_games[["game_id", "team", "team_targets_prior", "team_carries_prior"]],
                        on=["game_id", "team"], how="left")

    allowed = allowed.sort_values(["opponent", "position_group", "order"],
                                  kind="mergesort").reset_index(drop=True)
    league = allowed[allowed["game_id"].isin(set(done["game_id"]))]
    for stat in ALLOWED.values():
        allowed[f"{stat}_allowed"] = _prior_mean(allowed, ["opponent", "position_group"], stat,
                                                 OPPONENT_SPAN, OPPONENT_MIN_GAMES)
        # Against the league's own prior mean for that group, so the index is
        # leak-free too: a 2014 row is scaled by what defenses allowed before it.
        by_order = (league.groupby(["position_group", "order"])[stat].mean()
                    .rename("level").reset_index().sort_values(["position_group", "order"]))
        by_order["league"] = by_order.groupby("position_group")["level"].transform(
            lambda s: s.shift(1).expanding().mean())
        levels = allowed[["position_group", "order"]].merge(
            by_order[["position_group", "order", "league"]], on=["position_group", "order"],
            how="left")
        filled = levels.sort_values(["position_group", "order"]).groupby("position_group")["league"].ffill()
        levels["league"] = filled.reindex(levels.index)
        # Before any league history the level is missing; the index is then
        # missing too, and read as average below.
        with np.errstate(divide="ignore", invalid="ignore"):
            allowed[f"{stat}_index"] = (allowed[f"{stat}_allowed"].to_numpy()
                                        / levels["league"].to_numpy() - 1)
    index_columns = [f"{stat}_index" for stat in ALLOWED.values()]
    frame = frame.merge(allowed[["game_id", "opponent", "position_group", *index_columns]],
                        on=["game_id", "opponent", "position_group"], how="left")
    frame[index_columns] = frame[index_columns].fillna(0.0)

    context = context[["game_id", "home_team", "projected_margin", "projected_total"]]
    frame = frame.merge(context, on="game_id", how="left")
    home = frame["team"].eq(frame["home_team"])
    frame["margin"] = np.where(home, frame["projected_margin"], -frame["projected_margin"])
    frame["implied_points"] = (frame["projected_total"] + frame["margin"]) / 2
    frame["points"] = frame["implied_points"] - POINTS_CENTER
    frame["is_qb"] = frame["position"].eq("QB").astype(float)
    frame["is_rb"] = frame["position_group"].eq("RB").astype(float)
    frame["is_te"] = frame["position"].eq("TE").astype(float)

    frame = frame.sort_values(["gsis_id", "order"], kind="mergesort").reset_index(drop=True)
    frame["prior_games"] = frame.groupby("gsis_id").cumcount()
    frame["snap_prior"] = _prior_mean(frame, "gsis_id", "offense_pct", SNAP_SPAN)
    frame["snap_last"] = _last(frame, "gsis_id", "offense_pct")
    frame["attempts_long"] = _prior_mean(frame, "gsis_id", "attempts", LONG_SPAN)
    team_total = {"targets": "team_targets", "carries": "team_carries"}
    for opportunity, team_column in team_total.items():
        per_game = frame.groupby(["game_id", "team"])[opportunity].transform("sum")
        frame[f"{opportunity}_share"] = frame[opportunity] / per_game.where(per_game > 0)
        frame[f"{opportunity}_share_prior"] = _prior_mean(frame, "gsis_id",
                                                          f"{opportunity}_share", SHARE_SPAN)
        frame[f"{opportunity}_long"] = _prior_mean(frame, "gsis_id", opportunity, EFFICIENCY_SPAN)
    frame["touches"] = frame["targets"] + frame["carries"]
    frame["red_zone"] = frame["rz_targets"] + frame["rz_carries"]
    frame["scored"] = (frame["receiving_tds"] + frame["rushing_tds"]).gt(0).astype(float)
    frame.loc[frame["target"], "scored"] = np.nan
    rate = _prior_mean(frame, "gsis_id", "scored", LONG_SPAN).clip(0.02, 0.9)
    frame["rate_logit"] = np.log(rate / (1 - rate))
    frame["red_zone_log"] = np.log1p(_prior_mean(frame, "gsis_id", "red_zone", LONG_SPAN))
    frame["touches_log"] = np.log1p(_prior_mean(frame, "gsis_id", "touches", LONG_SPAN))
    return frame


def earlier_seasons_rate(frame: pd.DataFrame, numerator: str, denominator: str) -> pd.Series:
    """Each position's `numerator` per `denominator` over the seasons before
    each row's season, so a prior never sees the row's own season or anything
    after it. The first season, with nothing before it, uses itself -- it is
    only ever trained on, never tested.

    A rate over *all* finished games looked harmless (one league constant) and
    was a leak: the test that rewrites a mid-season week moved every earlier
    row's usage figure.
    """
    done = frame[~frame["target"]]
    by = (done.groupby(["position", "season"])
          .agg(top=(numerator, "sum"), bottom=(denominator, "sum")))
    earlier = by.groupby(level=0).cumsum().groupby(level=0).shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = (earlier["top"] / earlier["bottom"]).fillna(by["top"] / by["bottom"])
    seasons = sorted(set(frame["season"].astype(int)))
    full = pd.MultiIndex.from_product([sorted(set(frame["position"])), seasons],
                                      names=["position", "season"])
    # A season with no finished game yet (a week-1 build) takes the last rate
    # known -- which, rates being from earlier seasons, is also the right one.
    rate = rate.reindex(full).groupby(level=0).ffill()
    keys = pd.MultiIndex.from_arrays([frame["position"], frame["season"].astype(int)])
    return pd.Series(rate.reindex(keys).to_numpy(), index=frame.index)


def role_rate(frame: pd.DataFrame, stat: str) -> pd.Series:
    """What each position produced per game of full snap share, from earlier seasons."""
    return earlier_seasons_rate(frame, stat, "offense_pct")


def market_features(frame: pd.DataFrame, market: Market) -> pd.DataFrame:
    """The columns one market's model reads, derived from the shared frame."""
    stat = market.stat
    out = pd.DataFrame(index=frame.index)
    out["long"] = _prior_mean(frame, "gsis_id", stat, LONG_SPAN)
    out["short"] = _prior_mean(frame, "gsis_id", stat, SHORT_SPAN)
    for column in ("attempts_long", "snap_prior", "snap_last", "points", "margin", "is_qb"):
        out[column] = frame[column]
    out["allow"] = frame[f"{ALLOWED[stat]}_index"] * 100
    if stat in VOLUME:
        opportunity, team_column = VOLUME[stat]
        output_long = _prior_mean(frame, "gsis_id", stat, EFFICIENCY_SPAN)
        opportunities = frame[f"{opportunity}_long"]
        league_rate = earlier_seasons_rate(frame, stat, opportunity)
        per = (output_long + EFFICIENCY_PRIOR * league_rate) / (opportunities + EFFICIENCY_PRIOR)
        out["volume"] = (frame[f"{opportunity}_share_prior"] * frame[f"{team_column}_prior"] * per)
        out["volume"] = out["volume"].fillna(out["long"])
    else:
        out["volume"] = out["long"]
    role = role_rate(frame, stat) * frame["snap_prior"]
    games = frame["prior_games"].clip(upper=LONG_SPAN)
    for column in ("long", "short", "volume"):
        out[column] = (out[column] * games + SHRINK_GAMES * role) / (games + SHRINK_GAMES)
    level = out["long"]
    out["points_x"] = level * frame["points"] / POINTS_CENTER
    out["margin_x"] = level * frame["margin"] / MARGIN_SCALE
    out["allow_x"] = level * frame[f"{ALLOWED[stat]}_index"]
    return out


def eligible(frame: pd.DataFrame, positions: tuple[str, ...], min_share: float) -> pd.Series:
    share = frame["snap_prior"]
    # A quarterback's role is all or nothing, so a lower share is a backup.
    needed = np.where(frame["position"].eq("QB"), max(min_share, 0.6), min_share)
    return (frame["position"].isin(positions) & frame["prior_games"].ge(1)
            & share.ge(needed) & frame["implied_points"].notna())


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

# The pinball loss is smoothed within this share of the outcome's spread.
SMOOTHING_SHARE = 0.02


def fit_quantile(X: np.ndarray, y: np.ndarray, q: float, *,
                 smoothing: float | None = None) -> np.ndarray:
    """Linear quantile regression by a smoothed pinball loss.

    The check loss is made quadratic within `smoothing` of zero so L-BFGS can
    minimize it; on 17,000 receiver-games it reproduces statsmodels' QuantReg
    coefficients to within 2% and the held-out error to three decimals. The
    width scales with the outcome: a fixed one unit is nothing on yards but
    half a receptions residual, and it pulled that market's tails to the
    middle (its 10th percentile held 16% of games).
    """
    n = len(y)
    if smoothing is None:
        smoothing = max(SMOOTHING_SHARE * float(np.std(y)), 1e-3)

    def loss(beta):
        residual = y - X @ beta
        size = np.abs(residual)
        weight = np.where(residual >= 0, q, 1 - q)
        value = np.where(size <= smoothing, residual ** 2 / (2 * smoothing), size - smoothing / 2)
        slope = np.where(size <= smoothing, residual / smoothing, np.sign(residual)) * weight
        return float(np.mean(weight * value)), -(X.T @ slope) / n

    start = np.linalg.lstsq(X, y, rcond=None)[0]
    return minimize(loss, start, jac=True, method="L-BFGS-B",
                    options={"maxiter": 3000}).x


def fit_logistic(X: np.ndarray, y: np.ndarray, *, penalty: float = 1e-4) -> np.ndarray:
    """Logistic regression by L-BFGS with a whisper of L2 for stability."""
    n = len(y)

    def loss(beta):
        z = X @ beta
        p = 1 / (1 + np.exp(-z))
        value = np.mean(np.logaddexp(0, z) - y * z) + penalty * np.sum(beta[1:] ** 2) / 2
        grad = X.T @ (p - y) / n
        grad[1:] += penalty * beta[1:]
        return float(value), grad

    return minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                    options={"maxiter": 3000}).x


def _design(features: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    values = features[list(columns)].to_numpy(dtype=float)
    return np.column_stack([np.ones(len(values)), values])


@dataclass
class QuantileModel:
    market: Market
    coefficients: dict[float, np.ndarray]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Quantiles per row, sorted so that no line can cross another.

        Not clamped at zero: a back can finish on negative yards, and a floor
        pushed the rushing 10th percentile up until 13% of games fell below it.
        """
        raw = np.column_stack([X @ self.coefficients[q] for q in QUANTILES])
        if self.market.floor is not None:
            raw = np.maximum(raw, self.market.floor)
        return np.sort(raw, axis=1)


def jitter(size: int) -> np.ndarray:
    """The uniform draw a discrete market adds, fixed so builds reproduce."""
    return np.random.default_rng(JITTER_SEED).random(size)


def fit_market(features: pd.DataFrame, y: pd.Series, market: Market) -> QuantileModel:
    X = _design(features, market.features)
    target = y.to_numpy(dtype=float)
    if market.discrete:
        target = target + jitter(len(target))
    return QuantileModel(market, {q: fit_quantile(X, target, q) for q in QUANTILES})


def count_quantile(value: np.ndarray | float) -> np.ndarray | float:
    """A jittered quantile as the count's own quantile: at most k exactly when
    the jittered count is below k + 1."""
    return np.maximum(np.ceil(value) - 1, 0)


def _usable(features: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    return features[list(columns)].notna().all(axis=1)


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MarketScore:
    market: str
    label: str
    unit: str
    games: int
    error: float             # mean absolute error of the projected median
    baseline_error: float    # of the player's recent (16-game weighted) average
    coverage: dict[float, float]   # share of outcomes below each quantile
    interval_coverage: float       # share inside the 10th-90th percentile range

    @property
    def improvement(self) -> float:
        return 1 - self.error / self.baseline_error if self.baseline_error else 0.0


@dataclass(frozen=True)
class TouchdownScore:
    games: int
    log_loss: float
    baseline_log_loss: float   # each position's scoring rate in the training seasons
    brier: float
    rate: float
    calibration: tuple[tuple[float, float], ...]   # (predicted, observed) by decile


@dataclass(frozen=True)
class PlayerBacktest:
    first_season: int
    last_season: int
    markets: tuple[MarketScore, ...]
    touchdown: TouchdownScore | None


def _log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def backtest(frame: pd.DataFrame, *, first_test: int = FIRST_TEST_SEASON,
             last_test: int) -> PlayerBacktest | None:
    """Each season projected by models fitted only on the seasons before it."""
    history = frame[~frame["target"]]
    scores = []
    for market in MARKETS:
        features = market_features(history, market)
        # The bar is the player's own recent average as a reader would take it:
        # unshrunk, so the model gets no credit for its own prior.
        recent = _prior_mean(history, "gsis_id", market.stat, LONG_SPAN)
        rows = eligible(history, market.positions, market.min_share) & _usable(features, market.features)
        predicted, actual, baseline = [], [], []
        for season in range(first_test, last_test + 1):
            train = rows & history["season"].lt(season)
            test = rows & history["season"].eq(season)
            if train.sum() < 500 or not test.any():
                continue
            model = fit_market(features[train], history.loc[train, market.stat], market)
            predicted.append(model.predict(_design(features[test], market.features)))
            actual.append(history.loc[test, market.stat].to_numpy(dtype=float))
            baseline.append(recent[test].to_numpy(dtype=float))
        if not predicted:
            continue
        quantiles = np.vstack(predicted)
        y = np.concatenate(actual)
        median = quantiles[:, QUANTILES.index(0.5)]
        low, high = quantiles[:, QUANTILES.index(INTERVAL[0])], quantiles[:, QUANTILES.index(INTERVAL[1])]
        if market.discrete:
            # Scored on the count's own quantiles, and calibration on the
            # jittered count the quantiles describe.
            scored_y = y + jitter(len(y))
            median = count_quantile(median)
            inside = (y >= count_quantile(low)) & (y <= count_quantile(high))
        else:
            scored_y = y
            inside = (y >= low) & (y <= high)
        scores.append(MarketScore(
            market=market.key, label=market.label, unit=market.unit, games=len(y),
            error=float(np.mean(np.abs(y - median))),
            baseline_error=float(np.mean(np.abs(y - np.concatenate(baseline)))),
            coverage={q: float(np.mean(scored_y < quantiles[:, i])) for i, q in enumerate(QUANTILES)},
            interval_coverage=float(np.mean(inside)),
        ))

    touchdown = None
    rows = eligible(history, TOUCHDOWN_POSITIONS, TOUCHDOWN_MIN_SHARE) \
        & _usable(history, TOUCHDOWN_FEATURES) & history["scored"].notna()
    probabilities, outcomes, base = [], [], []
    for season in range(first_test, last_test + 1):
        train = rows & history["season"].lt(season)
        test = rows & history["season"].eq(season)
        if train.sum() < 500 or not test.any():
            continue
        beta = fit_logistic(_design(history[train], TOUCHDOWN_FEATURES),
                            history.loc[train, "scored"].to_numpy(dtype=float))
        z = _design(history[test], TOUCHDOWN_FEATURES) @ beta
        probabilities.append(1 / (1 + np.exp(-z)))
        outcomes.append(history.loc[test, "scored"].to_numpy(dtype=float))
        rates = history[train].groupby("position_group")["scored"].mean()
        base.append(history.loc[test, "position_group"].map(rates).to_numpy(dtype=float))
    if probabilities:
        p, y, b = np.concatenate(probabilities), np.concatenate(outcomes), np.concatenate(base)
        order = np.argsort(p, kind="mergesort")
        deciles = tuple((float(np.mean(p[chunk])), float(np.mean(y[chunk])))
                        for chunk in np.array_split(order, 10))
        touchdown = TouchdownScore(games=len(y), log_loss=_log_loss(p, y),
                                   baseline_log_loss=_log_loss(b, y),
                                   brier=float(np.mean((p - y) ** 2)), rate=float(np.mean(y)),
                                   calibration=deciles)
    if not scores and touchdown is None:
        return None
    return PlayerBacktest(first_season=first_test, last_season=last_test,
                          markets=tuple(scores), touchdown=touchdown)


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MarketProjection:
    market: str
    label: str
    unit: str
    median: float
    low: float                # 10th percentile
    high: float               # 90th percentile
    quantiles: dict[float, float]     # as fitted (jittered, for a count)
    discrete: bool = False

    def over_probability(self, line: float) -> float:
        """Chance of finishing over `line`, read off the fitted quantiles.

        Linear between the fitted quantiles and clamped outside them, so a
        line beyond the 10th-90th range reads as 10% or 90% rather than as an
        invented tail. For a count, over 4.5 means at least 5, which is the
        jittered count reaching 5.
        """
        levels = np.array(QUANTILES)
        values = np.array([self.quantiles[q] for q in QUANTILES])
        threshold = float(np.floor(line) + 1) if self.discrete else float(line)
        below = float(np.interp(threshold, values, levels, left=levels[0], right=levels[-1]))
        return 1 - below


@dataclass(frozen=True)
class PlayerProjection:
    gsis_id: str
    player: str
    team: str
    position: str
    status: str | None
    games: int                                  # finished games behind the figures
    snap_share: float | None                    # recency-weighted, before this game
    markets: dict[str, MarketProjection] = field(default_factory=dict)
    touchdown: float | None = None


def project(frame: pd.DataFrame) -> list[PlayerProjection]:
    """Fit every market on all finished history and project the target rows."""
    history = ~frame["target"]
    targets = frame[frame["target"]]
    if targets.empty:
        return []
    out: dict[str, PlayerProjection] = {}
    for row in targets.itertuples():
        out[row.gsis_id] = PlayerProjection(
            gsis_id=row.gsis_id, player=row.player, team=row.team, position=row.position,
            status=None, games=int(row.prior_games),
            snap_share=None if pd.isna(row.snap_prior) else float(row.snap_prior))

    for market in MARKETS:
        features = market_features(frame, market)
        usable = _usable(features, market.features)
        rows = eligible(frame, market.positions, market.min_share) & usable
        train = rows & history
        test = rows & frame["target"]
        if train.sum() < 500 or not test.any():
            continue
        model = fit_market(features[train], frame.loc[train, market.stat], market)
        predicted = model.predict(_design(features[test], market.features))
        for gsis_id, values in zip(frame.loc[test, "gsis_id"], predicted):
            quantiles = {q: float(v) for q, v in zip(QUANTILES, values)}
            shown = (lambda q: float(count_quantile(quantiles[q]))) if market.discrete \
                else (lambda q: quantiles[q])
            out[gsis_id].markets[market.key] = MarketProjection(
                market=market.key, label=market.label, unit=market.unit,
                median=shown(0.5), low=shown(INTERVAL[0]), high=shown(INTERVAL[1]),
                quantiles=quantiles, discrete=market.discrete)

    rows = eligible(frame, TOUCHDOWN_POSITIONS, TOUCHDOWN_MIN_SHARE) & _usable(frame, TOUCHDOWN_FEATURES)
    train = rows & history & frame["scored"].notna()
    test = rows & frame["target"]
    if train.sum() >= 500 and test.any():
        beta = fit_logistic(_design(frame[train], TOUCHDOWN_FEATURES),
                            frame.loc[train, "scored"].to_numpy(dtype=float))
        z = _design(frame[test], TOUCHDOWN_FEATURES) @ beta
        for gsis_id, p in zip(frame.loc[test, "gsis_id"], 1 / (1 + np.exp(-z))):
            current = out[gsis_id]
            out[gsis_id] = PlayerProjection(**{**current.__dict__, "touchdown": float(p)})
    return [p for p in out.values() if p.markets or p.touchdown is not None]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def cached_box_scores(corpus, seasons: list[int], cache_dir: Path) -> pd.DataFrame:
    """Box scores per season, rebuilt only when that season's pbp file changes."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for season in seasons:
        path = corpus.path("pbp", season)
        if not path.exists():
            continue
        sha = corpus.manifest("pbp", season)["sha256"]
        target = cache_dir / f"box_{season}.parquet"
        stamp = cache_dir / f"box_{season}.json"
        key = {"sha256": sha, "columns": cache_key(BOX_COLUMNS, box_scores)}
        if target.exists() and stamp.exists() and stamp_matches(stamp, key):
            corpus.used[f"pbp/{season}"] = corpus.manifest("pbp", season)
            frames.append(pd.read_parquet(target))
            continue
        pbp = corpus.read("pbp", season, columns=BOX_COLUMNS, refresh=False)
        rows = box_scores(pbp)
        rows.to_parquet(target, index=False)
        stamp.write_text(json.dumps({"season": season, **key}))
        frames.append(rows)
    if not frames:
        return box_scores(pd.DataFrame(columns=BOX_COLUMNS))
    return pd.concat(frames, ignore_index=True)


def load_rows(corpus, *, finished_ids: set[str], last_season: int, cache_dir: Path) -> pd.DataFrame:
    seasons = list(range(FIRST_SNAP_SEASON, last_season + 1))
    box = cached_box_scores(corpus, seasons, cache_dir)
    snaps = corpus.read("snap_counts", seasons, refresh=False)
    players = corpus.read("players", refresh=False)
    return player_games(box, appearances(snaps, players), finished_ids)


def _backtest_from_json(payload: dict) -> PlayerBacktest:
    markets = tuple(MarketScore(**{**m, "coverage": {float(k): v for k, v in m["coverage"].items()}})
                    for m in payload["markets"])
    td = payload.get("touchdown")
    touchdown = (TouchdownScore(**{**td, "calibration": tuple(tuple(pair) for pair in td["calibration"])})
                 if td else None)
    return PlayerBacktest(first_season=payload["first_season"], last_season=payload["last_season"],
                          markets=markets, touchdown=touchdown)


def backtest_key(frame: pd.DataFrame, last_test: int) -> str:
    """What a backtest depends on: the model, its span and the finished rows."""
    history = frame[~frame["target"] & frame["season"].le(last_test)]
    digest = hashlib.sha256()
    digest.update(f"{MODEL_VERSION}:{FIRST_TEST_SEASON}:{last_test}:{len(history)}".encode())
    digest.update(",".join(sorted(set(history["game_id"]))).encode())
    digest.update(np.round(history[STATS].to_numpy(dtype=float).sum(axis=0), 3).tobytes())
    # The features too, not just the outcomes: they carry the game model's
    # held-out projections, so a change to the game model changes every player
    # backtest while leaving every box score where it was -- and a key on the
    # outcomes alone served the old record for the new model.
    features = sorted({c for m in MARKETS for c in m.features} | set(TOUCHDOWN_FEATURES)
                      | {"projected_margin", "projected_total"})
    present = [c for c in features if c in history.columns]
    digest.update(",".join(present).encode())
    digest.update(pd.util.hash_pandas_object(history[present], index=False).to_numpy().tobytes())
    return digest.hexdigest()[:20]


def cached_backtest(frame: pd.DataFrame, *, last_test: int, cache_dir: Path) -> PlayerBacktest | None:
    """The held-out record, recomputed only when its inputs change.

    Two hundred quantile fits take about fifteen seconds, and between two
    builds in the same week nothing they read has changed.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"player_backtest_{backtest_key(frame, last_test)}.json"
    if path.exists():
        return _backtest_from_json(json.loads(path.read_text()))
    result = backtest(frame, last_test=last_test)
    if result is not None:
        path.write_text(json.dumps(asdict(result)))
    return result
