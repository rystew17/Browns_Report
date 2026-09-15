"""The local parquet corpus: nflverse files on disk, each with a manifest.

A report reads several seasons of play-by-play plus a dozen smaller files.
Downloading them per build would be slow and impolite, so they live under
`data/corpus/{dataset}/{season}.parquet`, written byte-for-byte as served,
beside a `.json` manifest holding the URL, fetch time and sha256.

Refresh rules:

* A **past season** is fetched once. nflverse can reprocess old seasons, so
  `refresh(force=True)` exists, but a normal build never re-downloads 1999.
* The **current season** and **non-seasonal files** (schedules, players, NGS)
  are re-fetched once they are older than `max_age`.
* A file that is **not published yet** (FTN charting early in a season) gets
  an `.absent.json` marker, so each build does not ask again; the marker ages
  out on the same clock.

Every read re-hashes the file against its manifest. A corpus file that no
longer matches what was served is an error, never a silent substitution.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from browns_report.config import CURRENT_SEASON
from browns_report.sources import nflverse
from browns_report.sources.http import FetchResult

Downloader = Callable[[str, "int | None", Path], FetchResult]
Clock = Callable[[], datetime]

DEFAULT_MAX_AGE = timedelta(hours=6)


class CorpusIntegrityError(RuntimeError):
    """A corpus file's bytes no longer match the hash recorded when fetched."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Corpus:
    root: Path
    downloader: Downloader = nflverse.download_dataset
    clock: Clock = _utcnow
    max_age: timedelta = DEFAULT_MAX_AGE
    current_season: int = CURRENT_SEASON
    # Manifests of every file read through this instance, for the build's
    # provenance appendix.
    used: dict[str, dict] = field(default_factory=dict)

    # -- paths ---------------------------------------------------------------

    def path(self, name: str, season: int | None = None) -> Path:
        stem = str(season) if nflverse.DATASETS[name].seasonal else "all"
        return self.root / name / f"{stem}.parquet"

    @staticmethod
    def _manifest_path(path: Path) -> Path:
        return path.with_suffix(".json")

    @staticmethod
    def _absent_path(path: Path) -> Path:
        return path.with_suffix(".absent.json")

    # -- freshness -----------------------------------------------------------

    def _is_frozen(self, name: str, season: int | None) -> bool:
        return nflverse.DATASETS[name].seasonal and season is not None \
            and season < self.current_season

    def _stale(self, stamped: str) -> bool:
        return self.clock() - datetime.fromisoformat(stamped) >= self.max_age

    # -- fetching ------------------------------------------------------------

    def ensure(self, name: str, season: int | None = None, *, force: bool = False) -> Path | None:
        """Make sure the file is on disk and fresh enough; None if unpublished."""
        path = self.path(name, season)
        manifest = self._manifest_path(path)
        absent = self._absent_path(path)

        if not force:
            if path.exists() and manifest.exists():
                if self._is_frozen(name, season):
                    return path
                if not self._stale(json.loads(manifest.read_text())["fetched_at"]):
                    return path
            elif absent.exists() and not self._stale(
                    json.loads(absent.read_text())["checked_at"]):
                return None

        try:
            result = self.downloader(name, season, path)
        except nflverse.DatasetNotPublished as exc:
            absent.parent.mkdir(parents=True, exist_ok=True)
            absent.write_text(json.dumps({
                "dataset": name, "season": season,
                "checked_at": self.clock().isoformat(), "detail": str(exc),
            }, indent=2))
            # A stale copy on disk is still better than none; keep serving it.
            return path if path.exists() and manifest.exists() else None

        manifest.write_text(json.dumps({
            "dataset": name,
            "season": season,
            "url": result.url,
            "source": result.source,
            "fetched_at": self.clock().isoformat(),
            "http_status": result.http_status,
            "sha256": result.sha256,
            "byte_count": result.byte_count,
        }, indent=2))
        absent.unlink(missing_ok=True)
        return path

    # -- reading -------------------------------------------------------------

    def manifest(self, name: str, season: int | None = None) -> dict:
        return json.loads(self._manifest_path(self.path(name, season)).read_text())

    def read(
        self,
        name: str,
        seasons: Sequence[int] | int | None = None,
        *,
        columns: Sequence[str] | None = None,
        refresh: bool = True,
    ) -> pd.DataFrame:
        """Read one dataset across seasons, verifying every file's hash.

        Unpublished seasons are skipped. If none of the requested files
        exists, the result is an empty frame -- the caller decides whether an
        absent dataset matters (FTN missing is ordinary; pbp missing is not).
        """
        if seasons is None or not nflverse.DATASETS[name].seasonal:
            wanted: list[int | None] = [None]
        elif isinstance(seasons, int):
            wanted = [seasons]
        else:
            wanted = list(seasons)

        frames = []
        for season in wanted:
            path = self.ensure(name, season) if refresh else self.path(name, season)
            if path is None or not path.exists():
                continue
            manifest = self.manifest(name, season)
            actual = _sha256(path)
            if actual != manifest["sha256"]:
                raise CorpusIntegrityError(
                    f"{path} hashes to {actual}, but {manifest['sha256']} was served")
            self.used[f"{name}/{path.stem}"] = manifest
            frames.append(pd.read_parquet(path, columns=list(columns) if columns else None))

        if not frames:
            return pd.DataFrame(columns=list(columns) if columns else None)
        return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

    def provenance(self) -> list[dict]:
        """Manifest rows for everything read, sorted for stable output."""
        return [self.used[key] for key in sorted(self.used)]
