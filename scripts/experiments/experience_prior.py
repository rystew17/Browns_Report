"""Re-measure the quarterback experience prior that the code already states.

The handoff's lesson: a recorded explanation decays, and the one in the
comment was three months old and wrong in its headline claim. Ours says a
career first start runs 0.170 EPA per dropback below league, rising with
experience (`quarterbacks.EXPERIENCE_PRIOR`, measured on 2010-2025). This
re-measures it the same way and prints the two side by side. It changes
nothing on its own.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from browns_report.config import load_settings
from browns_report.ingest.corpus import Corpus
from browns_report.projections import history
from browns_report.projections import quarterbacks as qb

BUCKETS = ((0, 1, "1st start"), (1, 3, "2nd-3rd"), (3, 8, "4th-8th"),
           (8, 16, "9th-16th"), (16, 40, "17th-40th"), (40, 10_000, "41st on"))


def main(first: int = 2010, last: int = 2025) -> None:
    settings = load_settings()
    corpus = Corpus(settings.data_dir / "corpus")
    past = history.load(corpus, as_of=datetime(2026, 2, 20, tzinfo=timezone.utc),
                        cache_dir=settings.data_dir / "derived", last_season=last)
    games, passers = past.games, past.passers
    league = (passers.groupby("season")["qb_epa"].sum()
              / passers.groupby("season")["dropbacks"].sum())

    # Starts in kickoff order, so "prior starts" counts only earlier ones.
    starters = []
    for side in ("home", "away"):
        part = games.loc[games["finished"], ["game_id", "season", f"{side}_qb_id"]]
        starters.append(part.rename(columns={f"{side}_qb_id": "passer_player_id"}))
    starts = pd.concat(starters).dropna(subset=["passer_player_id"])
    order = {gid: i for i, gid in enumerate(games["game_id"])}
    starts["order"] = starts["game_id"].map(order)
    starts = starts.sort_values("order", kind="mergesort")
    starts["prior"] = starts.groupby("passer_player_id").cumcount()

    rows = starts.merge(passers[["game_id", "passer_player_id", "dropbacks", "qb_epa"]],
                        on=["game_id", "passer_player_id"], how="inner")
    rows = rows[rows["season"].between(first, last) & (rows["dropbacks"] > 0)]
    rows["above"] = rows["qb_epa"] - rows["season"].map(league) * rows["dropbacks"]

    print(f"{'bucket':<12}{'starts':>8}{'dropbacks':>11}{'measured':>10}{'in code':>10}")
    for low, high, label in BUCKETS:
        part = rows[(rows["prior"] >= low) & (rows["prior"] < high)]
        if part.empty:
            continue
        value = part["above"].sum() / part["dropbacks"].sum()
        coded = qb.experience_prior(low)
        flag = "  <-- differs" if abs(value - coded) > 0.02 else ""
        print(f"{label:<12}{len(part):>8}{int(part['dropbacks'].sum()):>11}"
              f"{value:>10.3f}{coded:>10.3f}{flag}")
    print(f"\nleague EPA per dropback by season, {first} to {last}: "
          f"{league.loc[first]:+.4f} to {league.loc[last]:+.4f}")
    recent = rows[rows["season"] >= last - 4]
    first_starts = recent[recent["prior"] == 0]
    print(f"first starts in the last five seasons: {len(first_starts)} games, "
          f"{first_starts['above'].sum() / first_starts['dropbacks'].sum():+.3f} against league")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
