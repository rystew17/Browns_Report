"""Attach a projection to a report build.

Kept apart from `metrics.team_report`, which reads only the bundle: projecting
walks twenty-seven seasons of schedules and eighteen of play-by-play, which the
bundle deliberately does not carry. A projection that cannot be built -- no
play-by-play on disk, a game missing from the schedule -- leaves the report
without one and says why, rather than stopping the whole build.
"""

from __future__ import annotations

from browns_report.ingest.corpus import Corpus
from browns_report.projections import engine, history


def attach(settings, bundle, data, *, corpus: Corpus | None = None) -> list[str]:
    """Project the bundle's game onto `data`; returns any warnings."""
    corpus = corpus or Corpus(settings.data_dir / "corpus")
    try:
        past = history.load(corpus, as_of=bundle.as_of,
                            cache_dir=settings.data_dir / "derived",
                            last_season=bundle.game.season)
        projection = engine.project(past.games, past.passers, bundle.game.game_id)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        data.projection = None
        data.projection_detail = None
        data.projection_provenance = []
        return [f"no projection: {exc}"]
    data.projection = projection.game
    data.projection_detail = projection
    data.projection_provenance = corpus.provenance()
    return []
