# Browns Report

A weekly, team-first game preview for Cleveland Browns games: the two teams,
their units and how those units match up, with players shown as supporting
detail. The football counterpart of `guards-report`.

Rules the whole project is built around:

* **Every number is verifiable.** Each figure traces to a source URL, a fetch
  timestamp and the sha256 of the archived payload.
* **No language model does arithmetic, or writes prose.** Calculations are pure
  functions with their formula in the docstring; written notes are computed
  from the same numbers.
* **Finished regular-season and postseason games only.** Preseason and
  in-progress games never enter a figure.
* **Team first.** Pages open with the team and unit view; injuries and depth
  charts roll up into unit health.
* **Free data only.**

## Data sources

| source | used for |
|---|---|
| nflverse release files | play-by-play (EPA, CPOE), team and player totals, snap counts, depth-chart snapshots, weekly injury report, Next Gen Stats, PFR advanced stats, FTN charting, id crosswalk |
| nflverse `games.csv` | schedule, rest, roof, closing spread / total / moneyline |
| Club sites (`/team/injury-report/`) | practice report day by day, for both clubs in the matchup |
| NFL.com `/injuries/` | league-wide report, cross-check |
| ESPN core and site.web APIs | live depth chart, injury notes, game summary |
| National Weather Service | kickoff forecast |

## Running it

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest -q             # offline suite
.venv/Scripts/python -m pytest -m network -q  # live schema checks
```

Configuration comes from `.env`; see `.env.example`.

## Layout

```
src/browns_report/
  sources/   fetching and decoding, one module per provider; no arithmetic
  teams.py   the 32 clubs as constants
  config.py  hosts, ids, politeness, settings
tests/       offline parser tests with saved pages, and network schema checks
```
