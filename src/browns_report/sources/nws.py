"""Client for the National Weather Service API (api.weather.gov).

A forecast takes two requests: `/points/{lat},{lon}` names the forecast grid
for a location, and the grid's `forecastHourly` link carries the hours. The
grid for a stadium never moves, but NWS asks clients to resolve it rather than
hard-code it, so we do.

Only outdoor stadiums and open retractable roofs get a forecast; a dome's
weather is a constant, not a fact about the day.
"""

from __future__ import annotations

from typing import Any

from browns_report.config import NWS_BASE
from browns_report.sources.http import Archiver, FetchResult, fetch

SOURCE = "nws"


def point(archiver: Archiver, *, lat: float, lon: float) -> FetchResult:
    # NWS rejects more than four decimal places.
    return fetch(f"{NWS_BASE}/points/{lat:.4f},{lon:.4f}", source=SOURCE,
                 archiver=archiver)


def hourly_forecast(archiver: Archiver, *, lat: float, lon: float) -> FetchResult:
    grid = point(archiver, lat=lat, lon=lon).json()
    return fetch(grid["properties"]["forecastHourly"], source=SOURCE,
                 archiver=archiver)


def parse_hourly(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per forecast hour, units as published (°F, mph text)."""
    rows = []
    for period in payload.get("properties", {}).get("periods", []):
        precip = period.get("probabilityOfPrecipitation") or {}
        rows.append({
            "start": period.get("startTime"),
            "temperature_f": period.get("temperature"),
            "wind_speed": period.get("windSpeed"),
            "wind_direction": period.get("windDirection"),
            "precip_pct": precip.get("value"),
            "short_forecast": period.get("shortForecast"),
        })
    return rows
