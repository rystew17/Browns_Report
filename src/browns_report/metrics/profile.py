"""Team profiles: every team's metrics over a window, with league and ranks.

A window is a set of games per team: the season in progress, the last three
or five games each team has played, or the prior season. For each window the
profile holds, for all teams:

* offense and defense rates (`metrics.team`), drive rates (`metrics.drives`)
  and special teams (`metrics.special_teams`)
* a league row computed from the **summed** totals of every team
* ranks 1..N, where 1 is best for the metric's direction; metrics with no
  good direction (pass rate, depth of target) rank highest-first and are
  marked neutral in `DIRECTIONS`

Ranks and league rows always come from all teams, never just the two in the
game, so "5th in the league" means what it says.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from browns_report.metrics import coaching as coaching_mod
from browns_report.metrics import drives as drives_mod
from browns_report.metrics import special_teams as st_mod
from browns_report.metrics import team as team_mod
from browns_report.metrics.results import team_games

# True: higher is better for the offense (so lower is better for a defense).
# None: no good direction; ranked highest-first, shown without judgment.
DIRECTIONS: dict[str, bool | None] = {
    "epa_per_play": True, "success_rate": True, "dropback_rate": None,
    "epa_per_dropback": True, "dropback_success_rate": True,
    "epa_per_designed_run": True, "run_success_rate": True,
    "yards_per_designed_run": True, "stuff_rate": False, "explosive_run_rate": True,
    "explosive_pass_rate": True, "sack_rate": False, "hit_or_sack_rate": False,
    "completion_rate": True, "adot": None, "cpoe": True, "interception_rate": False,
    "fumble_recovery_rate": True, "havoc_rate": False, "early_neutral_proe": None,
    "third_down_rate": True, "fourth_down_rate": True,
    "leading_epa_per_play": True, "trailing_epa_per_play": True,
    "one_score_epa_per_play": True, "two_minute_epa_per_play": True,
    # drives
    "points_per_drive": True, "yards_per_drive": True, "plays_per_drive": None,
    "touchdown_rate": True, "field_goal_rate": None, "punt_rate": False,
    "three_and_out_rate": False, "turnover_rate": False, "start_own_yardline": True,
    "red_zone_td_rate": True,
    # special teams (a team's own; there is no defense side)
    "fg_rate": True, "xp_rate": True, "punt_inside20_rate": True,
    "st_epa_per_game": True, "fg_over_expected_per_game": True,
    # Over league average per attempt: the comparable special-teams figures.
    "st_oa_per_game": True, "fg_epa_oa": True, "xp_epa_oa": True, "punt_epa_oa": True,
    "punt_return_epa_oa": True, "kick_return_epa_oa": True, "kick_coverage_epa_oa": True,
    # tempo and coaching
    "neutral_seconds_per_play": None,
    "penalties_per_game": False, "penalty_yards_per_game": False,
    "fourth_down_go_rate": None, "short_fourth_down_go_rate": None,
    # traditional team stats
    "total_yards_per_game": True, "yards_per_play": True, "pass_yards_per_game": True,
    "rush_yards_per_game": True, "first_downs_per_game": True,
    "offensive_plays_per_game": None, "yards_per_attempt": True, "yards_per_carry": True,
    "sacks_per_game": False, "giveaways_per_game": False,
    "turnover_margin_per_game": True, "time_of_possession_per_game": None,
    "red_zone_trips_per_game": True,
    "points_per_game": True, "points_allowed_per_game": False,
    "point_differential_per_game": True,
    "epa_per_game": True, "dropbacks_per_game": None, "designed_runs_per_game": None,
}


@dataclass(frozen=True)
class WindowSpec:
    label: str
    season: int
    last_n: int | None = None


@dataclass
class WindowProfile:
    spec: WindowSpec
    games: dict[str, list[str]]
    offense: pd.DataFrame      # index team
    defense: pd.DataFrame
    drives_offense: pd.DataFrame
    drives_defense: pd.DataFrame
    special_teams: pd.DataFrame
    coaching: pd.DataFrame | None = None
    scoring: pd.DataFrame | None = None
    league: dict[str, pd.Series] = field(default_factory=dict)
    ranks: dict[str, pd.DataFrame] = field(default_factory=dict)
    # Weighted windows only (metrics.blend): each team's prior-season share,
    # and the share used for the league row.
    prior_share: dict[str, float] = field(default_factory=dict)
    league_prior_share: float | None = None


def games_by_team(schedule_games: pd.DataFrame, *, season: int,
                  last_n: int | None = None) -> dict[str, list[str]]:
    """Each team's finished game ids in the season, oldest first."""
    games = team_games(schedule_games[schedule_games["season"] == season])
    out: dict[str, list[str]] = {}
    for team, rows in games.groupby("team", sort=True):
        ids = list(rows.sort_values("kickoff_utc")["game_id"])
        out[team] = ids[-last_n:] if last_n else ids
    return out


def sum_window(totals: pd.DataFrame, games: dict[str, list[str]]) -> pd.DataFrame:
    """Sum per-game atoms over each team's window; adds a `games` column."""
    selection = pd.DataFrame(
        [(team, gid) for team, ids in games.items() for gid in ids],
        columns=["team", "game_id"])
    chosen = totals.merge(selection, on=["team", "game_id"], how="inner")
    numeric = [c for c in chosen.columns if c not in ("game_id", "team", "side")]
    summed = chosen.groupby("team", sort=True)[numeric].sum()
    summed["games"] = pd.Series({t: len(ids) for t, ids in games.items()})
    return summed.reset_index()


def league_row(totals: pd.DataFrame, games: dict[str, list[str]]) -> pd.DataFrame:
    """One row: every team's window atoms summed together."""
    summed = sum_window(totals, games)
    numeric = [c for c in summed.columns if c != "team"]
    row = summed[numeric].sum().to_frame().T
    row.insert(0, "team", "league")
    return row


def rank_frame(frame: pd.DataFrame, *, side: str) -> pd.DataFrame:
    """Ranks 1..N per metric column present in DIRECTIONS; 1 is best."""
    ranks = pd.DataFrame(index=frame.index)
    for metric, higher_better in DIRECTIONS.items():
        if metric not in frame.columns:
            continue
        if higher_better is None:
            ascending = False
        else:
            better_high = higher_better if side in ("offense", "special_teams") else not higher_better
            ascending = not better_high
        ranks[metric] = frame[metric].rank(ascending=ascending, method="min", na_option="keep")
    return ranks


def build_window(plays: pd.DataFrame, drives: pd.DataFrame, schedule_games: pd.DataFrame,
                 spec: WindowSpec) -> WindowProfile:
    """All teams' profile for one window. `plays` prepared; `drives` from
    `drives.drive_table`; `schedule_games` finished games with kickoffs."""
    games = games_by_team(schedule_games, season=spec.season, last_n=spec.last_n)
    if not games:
        # Before a season's first game there is nothing to measure. An empty
        # window lets a Week 1 preview render its prior-season context.
        empty = pd.DataFrame()
        return WindowProfile(spec=spec, games={}, offense=empty, defense=empty,
                             drives_offense=empty, drives_defense=empty,
                             special_teams=empty, coaching=empty, scoring=empty)
    season_plays = plays[plays["season"] == spec.season]
    season_drives = drives[drives["game_id"].isin(set(season_plays["game_id"]))]

    profile = WindowProfile(spec=spec, games=games, offense=None, defense=None,
                            drives_offense=None, drives_defense=None, special_teams=None)
    summed_sides = {}
    for side in team_mod.SIDES:
        totals = team_mod.game_totals(season_plays, side)
        summed_sides[side] = sum_window(totals, games)
        setattr(profile, side, team_mod.rates(summed_sides[side]).set_index("team"))
        profile.league[side] = team_mod.rates(league_row(totals, games)).iloc[0]

        d_totals = drives_mod.game_totals(season_drives, side)
        d_rates = drives_mod.rates(sum_window(d_totals, games)).set_index("team")
        setattr(profile, f"drives_{side}", d_rates)
        profile.league[f"drives_{side}"] = drives_mod.rates(league_row(d_totals, games)).iloc[0]
        profile.ranks[f"drives_{side}"] = rank_frame(d_rates, side=side)

    # Turnover margin needs both sides: a team's takeaways are the giveaways
    # recorded against its defense. Across the league it is zero by definition.
    offense_sum = summed_sides["offense"].set_index("team")
    defense_sum = summed_sides["defense"].set_index("team")
    takeaways = defense_sum["giveaways"].reindex(offense_sum.index).fillna(0.0)
    played = offense_sum["games"].where(offense_sum["games"] > 0)
    profile.offense["turnover_margin_per_game"] = (
        (takeaways - offense_sum["giveaways"]) / played).reindex(profile.offense.index)
    profile.league["offense"]["turnover_margin_per_game"] = 0.0
    for side in team_mod.SIDES:
        profile.ranks[side] = rank_frame(getattr(profile, side), side=side)

    st_totals = st_mod.game_totals(season_plays)
    st_summed = sum_window(st_totals, games)
    st_league_summed = league_row(st_totals, games)
    over_avg = st_mod.over_average(st_summed, st_league_summed.iloc[0]).set_index("team")
    profile.special_teams = st_mod.rates(st_summed).set_index("team").join(over_avg)
    profile.league["special_teams"] = st_mod.rates(st_league_summed).iloc[0]
    profile.ranks["special_teams"] = rank_frame(profile.special_teams, side="special_teams")

    c_totals = coaching_mod.game_totals(season_plays)
    profile.coaching = coaching_mod.rates(sum_window(c_totals, games)).set_index("team")
    profile.league["coaching"] = coaching_mod.rates(league_row(c_totals, games)).iloc[0]
    profile.ranks["coaching"] = rank_frame(profile.coaching, side="special_teams")

    # Scoring from final scores, over the same games.
    results_rows = team_games(schedule_games[schedule_games["season"] == spec.season])
    selection = pd.DataFrame([(team, gid) for team, ids in games.items() for gid in ids],
                             columns=["team", "game_id"])
    chosen = results_rows.merge(selection, on=["team", "game_id"], how="inner")
    points = chosen.groupby("team", sort=True)[["points_for", "points_against"]].sum()
    games_played = pd.Series({team: len(ids) for team, ids in games.items()}).reindex(points.index)
    profile.scoring = pd.DataFrame({
        "points_per_game": points["points_for"] / games_played,
        "points_allowed_per_game": points["points_against"] / games_played,
        "point_differential_per_game": (points["points_for"] - points["points_against"]) / games_played,
        "games": games_played,
    })
    profile.scoring.index.name = "team"
    total_games = float(games_played.sum())
    league_ppg = float(points["points_for"].sum()) / total_games if total_games else np.nan
    profile.league["scoring"] = pd.Series({
        "points_per_game": league_ppg, "points_allowed_per_game": league_ppg,
        "point_differential_per_game": 0.0})
    profile.ranks["scoring"] = rank_frame(profile.scoring, side="special_teams")
    return profile


def weekly_series(totals: pd.DataFrame, games: list[str], *, rate: str,
                  rolling: int = 3) -> pd.DataFrame:
    """One team's per-game rate and its rolling rate, in game order.

    The rolling value sums atoms across the last `rolling` games and then
    divides -- it is never the mean of per-game rates.
    """
    numerator, denominator = team_mod.RATES[rate]
    rows = totals.set_index("game_id").reindex(games)
    num = rows[numerator].fillna(0).to_numpy(dtype=float)
    den = rows[denominator].fillna(0).to_numpy(dtype=float)
    num_roll = pd.Series(num).rolling(rolling, min_periods=1).sum().to_numpy()
    den_roll = pd.Series(den).rolling(rolling, min_periods=1).sum().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        per_game = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        rolled = np.where(den_roll > 0, num_roll / np.where(den_roll > 0, den_roll, 1), np.nan)
    return pd.DataFrame({"game_id": games, rate: per_game, f"{rate}_rolling{rolling}": rolled})
