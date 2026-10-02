# Sunday slate report: handoff

Written 2026-10-02 by the agent that built the Browns report, for the agent
building the slate report. Everything below is from this repository and from
work done in it; where a number is quoted, it was measured here and the script
that measured it is named.

Read this file, then `RESUME.md` for the running history of the Browns build.

---

## 1. What is being built, and what was decided

A second report in **this repository**: every game of the week on its own
condensed page, built Sunday morning and again on Thursday.

Decisions already made by the owner (2026-10-02), so do not relitigate them:

| Decision | Choice |
|---|---|
| Code | A second report **inside this repo**, importing the existing engines. Nothing is copied or forked. |
| Page content | Team strip, unit matchups, the full projections block, book spread/moneyline/total, unit health and who is out. Plus anything else that earns its place. |
| Readability | Sections **collapsible and easy to navigate**. The mobile work of 2026-10-01 is not to be lost. |
| Schedule | Sunday morning build plus a Thursday build. |
| Players | Player **projections** on each page. **No props**, so no Odds API calls. |
| Betting | Book lines only, as the market states them. No verdicts, no edges, no staking. |

**The slate report therefore costs nothing to run.** Spreads, totals and
moneylines come from nflverse's schedule file, which this repo already reads
(`spread_line`, `total_line`, `home_moneyline`, `away_moneyline`,
`home_spread_odds`, `away_spread_odds`, `over_odds`, `under_odds`). The Odds
API is only needed for player props. Leave `odds/` untouched and spend no
credits; the Browns report keeps the 120-credit monthly cap to itself.

---

## 2. The one thing that will go wrong if you ignore it

**Do not call `engine.project()` once per game.**

`projections/engine.py::project` walks history, fits the model, *and runs the
whole walk-forward backtest* for the single game it is asked about. One Browns
build takes about 90 seconds, nearly all of it history loading and that
backtest. Fourteen games done naively is 20+ minutes and will likely hit the
Cloud Run memory limit (4 GiB, and the container also pays for the page cache
of everything it reads off the mounted bucket).

The slate build must do the expensive work **once** and the cheap work per
game:

Once per build:
- `history.load(corpus, as_of=..., cache_dir=..., last_season=...)` — 18 seasons
  of play-by-play, through the cached derived files.
- `model.features(games, passers)` — the whole feature frame.
- `backtest.run(games, frame, last_test=season-1)` — gives both the held-out
  record every page quotes *and* `held_out`, which the player model needs as
  context.
- `drives.cached_drives(...)` and one `simulation.Tables.fit(table_window(...))`
  per season.
- `players.load_rows(...)` and `players.cached_backtest(...)`.

Per game (seconds each):
- its row of the fitted projection,
- `simulation.closing_prices(...)` for cover/over/win (4,000 sims, ~0.3s),
- player projections for its candidates,
- render.

`engine.slate(games, frame, season=, week=)` already projects **every**
unfinished game of a week from one fit. It exists for the closing-line ledger
and is the right starting point. What it does not yet produce is the rest of
`contract.ProjectedGame` (win probability, key numbers, interval, drivers,
disagreement band). **The main refactor of this project** is to split
`engine.project` into:

- a `fit` step (features, training rows, one backtest, the margin distribution
  and its weights), and
- a `project_one(fit, game_id)` step that is cheap and loops.

Keep `engine.project()` working with its current signature so the Browns
report and its tests do not move.

`players.feature_frame(rows, context, target=..., candidates=...)` also takes
**one** target game and recomputes rolling features over every row each time.
Extend it to accept several targets at once rather than calling it per game.

---

## 3. What to reuse, unchanged

Import these; do not copy them.

| Area | Modules | Notes |
|---|---|---|
| Sources and provenance | `sources/http.py` (`FetchResult`, `Archiver`, retries, rate limits), `sources/nflverse.py`, `espn.py`, `injury_reports.py`, `nws.py` | Every fetch is archived with a URL, a timestamp and a sha256. That is the whole audit story. |
| Corpus | `ingest/corpus.py` | Hash-verified reads, staleness, "not published yet" markers that expire. |
| Boundaries | `ingest/boundaries.py` | Preseason out, finished games only, kickoffs resolved. Non-negotiable. |
| Game context | `ingest/game.py`, `ingest/preview.py` | `find_game`, and the bundle that carries sources plus provenance. |
| Team and unit metrics | `metrics/team.py`, `units.py`, `matchups.py`, `profile.py`, `blend.py`, `shrink.py`, `special_teams.py`, `coaching.py`, `drives.py`, `adjusted.py`, `results.py` | The weighted blend, the ranks, the six unit matchups and what each gap is worth. |
| Health and depth | `metrics/injuries.py`, `unit_health.py`, `depth.py`, `injury_base_rates.py`, `select_cards.py` | Availability per unit, who is out, and the measured play rate behind a designation. |
| Projections | `projections/` all of it | Elo, quarterback ratings, scoring ratings, the ridge layer, the margin distribution, the backtest, the possession simulation, the player model. |
| Render | `report/format.py`, `report/view.py`, `report/render_html.py`, `templates/report.html` | Formatting, the view models, the tier colouring, and the CSS contract. |
| Prose | `insight/story.py`, `grammar.py`, `voice.py`, `notes.py`, `projection.py` | Computed sentences. No LLM writes a word of the report. |
| App and ops | `app/main.py`, `app/schedule.py`, `publish/`, `Dockerfile`, `scripts/deploy.cmd` | Token gate, share links, run logs, retry, rebuild, the scheduler tick. |

What is **new**: slate selection, the per-game page composition, an index page,
the collapsible layout, and two new schedule slots.

---

## 4. The model, as it stands

Held out 2012-2025, against the closing line, measured in this repo:

| | Model | Closing line | Coin flip |
|---|---|---|---|
| Spread, mean absolute error | 10.1662 | 9.9736 | |
| Total, mean absolute error | 10.6308 | 10.5103 | |
| Win log loss | 0.6237 | 0.6116 | 0.6931 |
| Cover price log loss (simulation) | 0.7030 | | 0.6931 |
| Over price log loss (simulation) | 0.6969 | | 0.6931 |
| Winner picked | 65.1% | 66.4% | 55.6% (home team) |

Read that honestly on every page: **the model trails the closing line, and its
cover and over prices score worse than a coin flip.** A gap between the model
and the market is not an edge. The Browns report says so in its own words and
the slate report must too.

Player model: medians beat a player's own recent average by only 3-4%. Props
are "not measured" until 300 lines are graded.

### Adopted

- Margin Elo, quarterback ratings (the largest single gain), scoring ratings,
  ridge on standardised features, the key-number margin distribution.
- Wind from the NWS kickoff-hour forecast, and an undecided retractable roof
  counted as closed as often as that stadium closes it.
- The possession simulation for cover and over prices (`projections/simulation.py`).

### Tested and rejected, with the numbers, so nobody runs them again

| Candidate | Result | Script |
|---|---|---|
| Drive-level ratings | Lost the tuning window, then confirmation (+0.001, z -0.4) | `scripts/experiments/drive_model.py` |
| Opponent-adjusted ridge ratings | Won tuning by 0.0006, lost confirmation (z -0.5); replacing Elo costs 0.16 | `adjusted_ratings.py` |
| Narrowing the simulation (it is 15% too wide, scale 0.853 measured) | Lost the tuning window | `simulation_shape.py` |
| Key-number weights (3 wants 1.64x, 7 wants 2.37x) | Won tuning, lost confirmation (z -1.8) | `simulation_shape.py` |
| Game-script volume in the player model | Made rushing (z -2.6) and receiving (z -2.1) worse | `possession_simulation.py` |
| Availability in snaps | **z 1.78 against a bar of 2**: the nearest miss, not adopted | `availability_features.py` |

### Open, and not settled

1. **Availability** (above). Would put the model 0.023 from the closing line.
   Needs more games, and a check of what a Friday build actually sees: training
   read each week's finished injury file, which includes inactives published 90
   minutes before kickoff.
2. **A shared per-game factor in the simulation.** Measured: the two sides'
   scores move together within a matchup (about +12 points² of margin the
   simulation lacks), and drive count trades off against scoring rate
   (r = -0.375) while the simulation draws them independently. This is the one
   shape attempt the diagnostics support (`possession_dependence.py`).
3. **Team strength is not saturated** (+0.12, z 3.4, from perfect rest-of-season
   quality) but no as-of rating has extracted it, and part of it may be
   unknowable in advance (`saturation.py`).
4. **The quarterback serving mismatch**: trained on who actually started,
   served on the listed starter, never measured because the schedule overwrites
   the listed starter after the game.

**Every one of those was pre-registered before it ran.** Keep doing that: fix
the variants, the windows and the adoption rule in a committed script, then run
it once. Say null results out loud and leave them in the code.

---

## 5. Data, and where it stops

Free sources only. nflverse (play-by-play from 1999, schedules with closing
lines back to 1999, snap counts from 2013, depth charts, weekly injuries, Next
Gen Stats, Pro Football Reference advanced stats, FTN charting, the id
crosswalk), ESPN's core and `site.web` APIs, NFL.com's injury page, and the
National Weather Service.

Boundaries that must hold in the slate build exactly as they do here:

- Preseason excluded at fetch **and** in the parser.
- A game counts as finished only with a final score **and** a kickoff before
  the build cutoff.
- Depth-chart and injury snapshots take the latest at or before the cutoff, so
  a rebuild of an old report is reproducible.
- League averages come from summed team totals, never from averaging players.
- Conditions nflverse records after a game (wind, temperature, the roof's
  position) are withheld until the game is finished, so a rebuild cannot read
  what a live build could not.

`site.api.espn.com` returns 403 behind Akamai. Use `site.web.api.espn.com`.

---

## 6. House rules

These are the owner's, learned over this build. They are not style preferences
to be re-decided.

1. **No LLM computes anything.** Every figure comes from a tested pure
   function. `tests/test_no_llm_in_pipeline.py` guards it.
2. **Every number traces** to a source URL, a fetch timestamp and a sha256.
3. **Two builds of the same report are byte-identical** apart from the run id
   and timestamps. Seeds are fixed (`simulation.seed_for`, `players.JITTER_SEED`).
4. **Story over figures.** Prose says what a number means in plain units, with
   its rank. Never a bare EPA value in a sentence. See `insight/story.py`.
5. **No em dashes anywhere in prose.** `scripts/read_notes.py` fails the build's
   prose on them.
6. **American spelling** in prose and comments.
7. **Light theme pinned.** Red is good, blue is bad, the same scale as the
   Guardians report. Orange is for emphasis only.
8. **Current season leads**, with last season's weight shrinking each week.
9. **Readability is a feature.** Analysis belongs in cards that read as prose,
   not scattered bullets.

### The mobile contract, which was expensive to get right

Finished 2026-10-01. Every table fits a 375px screen (85 in a local build, 86 live) with no page scrolling,
and the layout is unchanged above 900px.

- The condensed layout runs to **900px**, not 760: the full one needs about
  1,280px, so a tablet in portrait needs it too.
- On a narrow screen: the raw season columns, the league average and the
  expected figure are hidden (`td.raw`, `th.win`, `td.win`), and each table
  carries a line saying where they went (`narrow_note`).
- The **team group header row is hidden entirely** (`thead tr.groups`) and the
  row beneath carries its own labels (`.narrow-cell`). Hiding only the group
  cells leaves their colspan holding the width and shifts every label along the
  row. This bug is easy to reintroduce.
- Headers have short forms (`view.SHORT_LABELS`, `head_label`), labels wrap,
  ranks sit under figures in dense tables, grids have rules down their columns,
  and the player appendix pins its name column while the rest scrolls.
- `tests/test_css_variables.py` holds these rules. Read it before touching the
  template's CSS.

For the slate's collapsible sections: use `<details>`/`<summary>` so they work
without JavaScript, keep each game's page addressable by a URL fragment, and
test at 375px before calling it done.

---

## 7. Ops, and the traps already paid for

**Deployment.** Cloud Run service `browns-report`, project `ham-and-frank-67`,
region `us-central1`, private bucket `browns-report-ham-and-frank-67` mounted
at `/gcs` by gcsfuse. CPU is billed per request, not always-on, which saves
about $100 a month. Cloud Scheduler hits `/api/tick` every 15 minutes between
8am and midnight Eastern; the tick holds its request open while a build runs,
because that request is what keeps the instance alive.

- **Deploy with `scripts\deploy.cmd` on Windows.** `deploy.sh` fails under Git
  Bash: it rewrites the `/gcs` mount path, and turning that off breaks gcloud's
  own launcher. The script refuses to deploy without an access token; the token
  lives in `.env`.
- A `POST` with no body to Cloud Run returns **411** before it reaches the app.
  Send `-d ''`.
- gcsfuse shows a file once it is closed, so write run logs whole rather than
  appending.

**The app** (`app/main.py`) already has: a token gate (404 without it, cookie
set from `?k=`), per-report **share links** signed with the token so a link
opens one report and nothing else, run logs mirrored to Cloud Run and saved in
the bucket, a single retry of a failed step while its slot is open, and a
rebuild button for a failed slot. Reuse all of it. You need two new slots in
`app/schedule.py` (Sunday morning, Thursday) alongside the Browns slots; keep
them independent so one report's failure cannot take the other's slot.

**Caches** live in `data/derived` and are keyed on the source file's sha256
**plus the columns read and the code that builds them** (`projections/cache.py`).
A cache keyed on the source alone silently serves rows built by old code. The
player backtest key also covers the features, because a change to the game
model changes every player feature while leaving the box scores alone.

**Traps that have already cost time here:**

- **NaN is truthy.** `row.get("x") or default` does not catch it, and it reaches
  the page as "nan" or crashes on `.strip()`. One injury row with a game status
  and no practice status stopped a closing build (2026-09-20). Guard at the
  boundary where a frame becomes a value.
- A Jinja **filter is not a function**: `bet.snapshot_at|stamp`, not
  `stamp(bet.snapshot_at)`. The reverse crashed a live build.
- **Windows Application Control** blocks binary wheels at random: pyarrow one
  day, scikit-learn's `_liblinear` the next, which stopped every local build on
  2026-10-02. scikit-learn was removed for that reason (`metrics/adjusted.py`
  now solves its own ridge). If an import dies with "Application Control
  policy", that is the cause; retry, and if it persists, drop the dependency.
- **Shell heredocs in this environment mangle complex content.** Write patch
  scripts to a file with the Write tool and run them.
- A job that behaves differently on its **first run of a day** is doing work
  conditioned on new data. Look there before anywhere else.

---

## 8. Suggested build order

Each step ends with something you can look at.

1. **Slate selection and one fit.** A `slate/` module that picks the week's
   games and produces, from one history load and one backtest, a projection for
   every one of them. Done when the week's margins and totals match what
   `engine.project` gives for the Browns game on its own.
2. **The refactor** in section 2: `fit` / `project_one`, and multi-target
   player features. Done when a 14-game slate builds in under three minutes
   locally and `engine.project` still passes its tests unchanged.
3. **One game's page.** Team strip, unit matchups, projections, book lines,
   unit health, player projections, in collapsible sections. Done when it reads
   well at 375px and the prose lint passes.
4. **The slate index**: every game, kickoff order, with the model's number and
   the market's beside it, each linking to its page.
5. **Schedule and deploy**: Sunday morning and Thursday slots, the same token,
   share links and run logs. Done when a build triggered from a phone publishes
   a link that opens for someone else.
6. **Then, and only then**, model work. Start with the open items in section 4,
   pre-registered.

### Verification, every step

- `pytest -q` offline (522 passing as of 2026-10-02), `-m network` for the
  source checks.
- `scripts/read_notes.py <report.html>` for the prose.
- Build the same report twice and diff: only the run id and timestamps may
  differ.
- Browser pane at 375, 414, 768 and 1280.
