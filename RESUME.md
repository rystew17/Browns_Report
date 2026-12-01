# Resume notes

Written so a fresh session can pick up without re-deriving anything.
Roadmap: `C:\Users\ryste\.claude\plans\take-a-peak-at-harmonic-snowglobe.md`
(published at https://claude.ai/artifact/W9hKUiH9JvJPHTVFd9uXVA).

## What this is

A weekly game preview for Cleveland Browns games, built as the football
counterpart of `C:\dev\guards-report`. Decisions the owner made:

* **Team first.** Team, unit and unit-vs-unit views are the primary content;
  ~32 player cards (about 15 offense, 15 defense, K, P) support them.
  Build team pages before player cards.
* **Free data only.** Paid sources (PFF, FTN, SIS) were priced and declined.
* **Full scope eventually:** preview, projections, odds page, Cloud Run app.
* **New repo**, copying guards-report's sport-agnostic layers; guards-report is
  never modified from here.

Rules carried over: every number traces to URL + timestamp + sha256; all math
in tested pure functions; no LLM anywhere (not even for prose); finished REG/
POST games only; light theme pinned.

## Run it

```
cd C:\dev\browns-report
.venv\Scripts\python.exe -m pytest -q             # offline
.venv\Scripts\python.exe -m pytest -m network -q  # live schema checks
```

## State

**Stage 0 (scaffold and data check): done 2026-09-14.** 24 offline tests, 28
network tests, all passing.

* `config.py` -- ids, hosts, per-host politeness, settings.
* `teams.py` -- the 32 clubs (nflverse abbreviations, names, club-site domains).
* `sources/http.py` -- copied from guards-report; per-host rate limits added.
* `sources/nflverse.py` -- release files through `fetch`, not nflreadpy.
* `sources/espn.py` -- core API (depth chart, injuries, events) and site.web
  summaries, with flatteners.
* `sources/injury_reports.py` -- club-site and NFL.com parsers.
* `sources/nws.py` -- hourly forecast.

**Stage 1 (ingest and corpus): done 2026-09-14.**

* `ingest/corpus.py` -- nflverse parquet under `data/corpus/{dataset}/{season}.parquet`
  with a JSON manifest (URL, fetch time, sha256). Past seasons fetched once;
  current season and non-seasonal files refresh after 6 h; unpublished files
  get an `.absent.json` marker; every read re-hashes against the manifest.
* `ingest/boundaries.py` -- ET kickoff to UTC; finished = competitive game type
  + final score + kickoff at least 5 h before the cutoff; snapshot-at-cutoff.
* `ingest/game.py` -- `find_game` (first game within 8 days; a bye is no game),
  `GameContext`. nflverse `spread_line` is the **home** margin.
* `ingest/snapshots.py` + `ingest/capture.py` -- daily JSON snapshots of both
  club sites, NFL.com and both ESPN depth charts, with provenance.
* `ingest/preview.py` -- `build_bundle` -> `ReportBundle` with `fingerprint()`
  (excludes run id, build time, ESPN summary, forecast) and `provenance()`.
* `venues.py` -- stadium coordinates for the NWS grid; forecast skipped for
  domes, closed roofs and venues abroad.
* CLI: `browns-report pull | snapshot | bundle`.

Gate met: two W2 bundles with the same cutoff fingerprint identically
(network test), and a live CLI build reads its own fresh snapshots.

**Stage 2 (team and unit metrics): done 2026-09-15.** 78 offline tests; the
Stage 2 network checks run on the full 2025 season and the live W2 bundle.

* `metrics/plays.py` -- every play classified once (scrimmage, dropback,
  designed run, pass attempt, explosive, stuff, neutral, havoc, air bucket,
  run lane, tempo gap). All metrics read these flags.
* `metrics/team.py` -- per-game atoms per team and side, then rates. **Sum
  atoms, then divide; never average rates.**
* `metrics/drives.py`, `special_teams.py`, `coaching.py`, `results.py`
  (Pythagorean, exponent 2.37), `adjusted.py` (ridge, alpha 250 -- a tuning
  constant to measure in Stage 7), `units.py` (9-cell pass grid, 7 run lanes,
  additive matchup expectation).
* `metrics/profile.py` -- windows, league rows from summed totals, ranks
  1..N with directions in `DIRECTIONS` (None = neutral, ranked high-first).
* `metrics/team_report.py` -- `build(bundle)`: windows season / last3 /
  last5 (within season) / prior, records, adjusted EPA by unit, schedule
  strength, trend series, pass grids and run lanes for both teams.
* `metrics/published.py` -- nflverse's own totals, recomputed to prove we
  read play-by-play the way they do.

**Stage 3 (team-first render): done 2026-09-15.** 116 offline tests; 6 render
network tests on the W2 report; checked in the browser pane at 1280 px and at
the 375 px phone preset (no horizontal overflow, no `nan`/`None` text).

* `metrics/matchups.py` -- six unit matchups per direction (passing, running,
  protection vs. pass rush, explosive passing, third down, red zone):
  expectation = offense + defense allowed - league; edge when the signed gap
  meets a per-metric threshold (1e-9 float tolerance). Uses the season in
  progress once both teams have 4 games, else the prior season. What to watch
  ranks by gap / threshold. Special-teams edge at 1.0 EPA/game over average.
* `report/format.py` (dash for any missing value, signed EPA with a real
  minus, ordinals, quarter-of-league rank tiers, sparklines, ET kickoff),
  `report/view.py` (row selection and a glossary built from metric
  constants), `report/render_html.py`, `report/templates/report.html`.
* Pages: Matchup (records, what to watch, both boards, special teams, game
  context), Team Profiles, CLE offense vs. OPP defense, OPP offense vs. CLE
  defense (tables, 9-cell pass grids, run lanes for 2025 and 2026), Special
  Teams (each phase over average), Sources & audit.
* CLI: `browns-report build [--date] [--game-id] [--as-of] [--no-live]` writes
  `out/{gameday}_{away}-at-{home}.html`.
* Preview: `browns-report-preview` in the workspace `.claude/launch.json`
  serves `out/` on port 8892.
* Jinja cannot evaluate pandas boolean selection; templates get plain dicts
  through `view.grid_cell`.

**Weighted window (owner's call, 2026-09-15).** 2026 leads from its first
game; 2025 only supplements, and fades out fast because teams change so much
year to year. `metrics/blend.py`: weighted = (1 - s) x 2026 rate + s x 2025
rate, s = 100% / 30% / 20% / 10% / 0% at 0 / 1 / 2 / 3 / 4+ games played. A
metric missing in one season uses the other. League rows use the median games
played. Totals, pass grids and run lanes are never weighted. Matchups, what
to watch, special-teams edge and record cards read the weighted window;
tables show Weighted (ranked) with raw 2026 and 2025 beside it. The earlier
rule (2025 only until 4 games, then a switch) was rejected.

**Shrinkage (owner's call, 2026-09-15).** `metrics/shrink.py`: each season's
rates are pulled toward that season's league average by their own sample,
w = n / (n + k), before the seasons are weighted. Constants in
`shrink.STABILIZERS` are **deliberately light** (5 red-zone trips, 40
dropbacks, 1.5 games): the owner rejected a first pass at 18/150/5 because it
washed out a genuine weakness -- "Cleveland is ASS in the Redzone and should
not [show] anything other than that". Shrinkage exists to kill the absurd
tail, not the signal; `test_shrink` pins that one game keeps real weight. Prompted by CLE ranking 32nd
in red-zone rate on an 0-for-2, which produced an expected red-zone rate of
0.8% on the board. Raw per-season columns stay unshrunk. Rates frames carry
their denominators so shrinkage can find them.

**Presentation (owner's call, 2026-09-15).** Every page leads with traditional
team stats and rankings (points, yards, first downs, third down, red zone,
turnovers, penalties); EPA and matchup expectations live in a separate
"Advanced: EPA and expected" section below. The matchup board is one compact
table per direction, not six cards, and carries a **Worth** column converting
each gap into points per game (EPA gap x that unit's plays per game) or
percentage points (rate matchups). Bare EPA figures were rejected as
unreadable.

Matchup expectations for rate metrics are clamped to 0-100%: one-game rates
can be extreme (CLE 0-for-2 in the red zone) and the additive form otherwise
leaves the range.

**Stage 4 (depth charts and unit health): done 2026-09-15.** 181 offline
tests, 10 render network tests.

* `metrics/units_map.py` -- one slot/position -> unit mapping (QB, RB, WR,
  TE, OL, DL, LB, CB, S, ST), covering 4-3 and 3-4 depth charts and snap-count
  vocabulary (`HB`, `OL`, `DB`).
* `metrics/depth.py` -- listed chart at the cutoff, movement against a week
  earlier (promoted / demoted / new / removed), snap share within a unit, and
  disagreements between the chart and the snaps.
* `metrics/injuries.py` -- one row per player merged from club site (day by
  day), NFL.com, the weekly file and ESPN, better source winning each field.
  `match_key` reduces names to letters and drops suffixes: the sources write
  "A.J. Player", "AJ Player" and "A.J. Player Jr."
* `metrics/injury_base_rates.py` -- P(plays) measured from the previous
  seasons' injury reports joined to snap counts through the player crosswalk
  (99.8% matched). 2023-25: Out 0.0% (n=3,467), Doubtful 0.7%, Questionable
  65.7% overall -- 52% after a DNP Friday, 71% after a full practice. Thin
  cells fall back to the status, then to overall; every answer carries its n.
* `metrics/unit_health.py` -- availability = sum(snap share x P(plays)) /
  sum(share), per unit, plus who is at risk.
* Report page **Depth & Unit Health**: availability per unit for both teams,
  the injury report with practice progression and measured play rates, the
  depth chart with snap shares and movement, and chart-vs-snaps flags.

Two corrections the first build forced:

* **ESPN statuses are snapshotted** (`espn_injuries`, captured from the game
  summary in one request). Official reports only exist during the practice
  week and only for that week's game, so a Tuesday rebuild had no injuries at
  all and every unit read 100%.
* **Snap shares are weighted across seasons** (`depth.blended_shares`, same
  weights as `metrics.blend`). Weighting on this season alone gave a player
  hurt since the opener a zero share, so two Browns on injured reserve cost
  their units nothing. A player with no snaps in *either* season still
  carries no weight -- there is nothing to measure him with.

Gotchas: in a Jinja template, `row.values[key]` resolves to `dict.values`,
the built-in method, not the `"values"` item -- every figure renders as a
dash while the view layer underneath is correct. Write `row['values'][key]`,
and assert against the rendered HTML rather than the view output, or the test
passes on an empty page. Depth-chart slot codes arrive **upper case** (`PK`, `P`, `LS`) while
the unit mapping spells them lower case -- compare case-insensitively or the
card set silently loses its kicker and punter. In `snap_share`, special teams
counts `st_snaps`, so requesting it as
an extra column duplicated it and every later reference became a frame. A
`{# comment #}` inside a `{% set %}` list is a Jinja syntax error. A literal
`&amp;` in template text is escaped twice.

Network tests share one data directory per module (`settings` fixture) so the
corpus downloads once; the offline-rebuild fixture has no snapshots by design,
so the capture path is covered by a separate live-build test.

**Stage 5 (supporting player cards): done 2026-09-15.** 191 offline tests,
12 render network tests, and the gate: our per-player atoms reproduce
nflverse's published `stats_player_week` figures per player-game (attempts,
completions, passing yards, carries, rushing yards, targets, receptions,
receiving yards), within a 0.5% allowance for laterals.

* `metrics/players.py` -- passing, rushing and receiving atoms per player per
  game, summed then divided; target and air-yards share and WOPR; percentiles
  among players who cleared the role's qualifier (40 dropbacks, 25 carries,
  15 targets). Sourced layers joined by id: NGS on `player_gsis_id`, PFR
  through the crosswalk, published counting stats for tackles, sacks, passes
  defensed and kicking (the play columns carried here do not name tacklers).
* `metrics/select_cards.py` -- usage first (35% of unit snaps), the club's
  chart fills the template (QB 1, RB 2, WR 4, TE 2, OL 5, DL 5, LB 3, CB 3,
  S 2, K, P), players ruled out dropped and replacements marked elevated.
* Report page **Player Appendix**: one table per position group per club,
  with a "vs position" percentile on each group's headline figure. Cards also
  carry into the unit pages.

Coverage facts worth keeping: NGS publishes only players who met its own
qualifier (32 passers league-wide in a week), and PFR's 2026 charting covered
four clubs in week 1 -- neither Cleveland nor Tampa Bay. Those columns are
dashes, never zeros.

Next: **Stage 6, computed prose.**

## Verified source facts (do not re-litigate)

Measured against live endpoints on 2026-09-14, the day after Week 1.

* **nflverse** release files are parquet, one per season, under
  `github.com/nflverse/nflverse-data/releases/download/{tag}/{file}`. Exact
  names are in `sources/nflverse.DATASETS`. Non-seasonal: `games.parquet`,
  `players.parquet`, `ngs_{passing,receiving,rushing}.parquet`,
  `qbr_week_level.parquet`, `officials.parquet`.
* `depth_charts` since 2025: daily snapshots keyed by `dt`, **no week column**.
* `injuries`: **one practice status per player-week** (the last day).
* `ftn_charting` 2026 **not yet posted**; `pbp_participation` is post-season
  only (2025 is the latest). A 404 surfaces as `DatasetNotPublished`.
* Crosswalk: all 48 active Browns players carry an ESPN id; the 9 misses were
  cut or practice-squad rookies. Depth-chart ESPN ids resolve >= 99%.
* **Club sites** (`/team/injury-report/`) are the only free source with the
  practice report **day by day**, and each club's page lists **both clubs in
  its matchup**. Day columns follow the game day (Wed/Thu/Fri for Sunday,
  Thu/Fri/Sat for Monday, Sun/Mon/Tue for a Wednesday opener) -- read from
  the header. 30 of 32 sites served the table; GB served no table, MIN reset
  the connection. Neither is on the Browns' 2026 schedule.
* **NFL.com** `/injuries/`: HTML, grouped by game day, latest practice status
  only. Agrees with the club site for the Browns in Week 1 (tested).
* **ESPN**: `site.api.espn.com` blocked curl (403) but served Python requests;
  `site.web.api.espn.com` served both, so that is the host we use. Depth-chart
  athletes are **not in rank order** inside a slot; sort by `rank`.
* **Next Gen Stats** direct API returns 401; nflverse republishes it nightly.
* Snap counts and PFR advanced stats originate at Pro-Football-Reference; we
  read only nflverse's copies.
* Browns 2026: W1 lost at JAX 10-34; W2 at TB Sept 20 (TB -8.5, total 40.5);
  W4 is Thursday Oct 1; bye in W11.

## Verified play-by-play facts (2025, all 570 team-games)

* nflverse `passing_epa` = sum `qb_epa` where `pass_attempt` or `sack`,
  two-point tries included (568/570; the 2 misses are a reversed sack logged
  as `no_play` and a pass after a blocked FG). `rushing_epa` = sum `epa` where
  `rush_attempt`, two-point tries and kneels included (exact). Attempts,
  completions, carries, rushing yards exclude two-point tries (exact). First
  downs use `first_down_pass` / `first_down_rush`. `pt_att` excludes blocked
  punts.
* `rush == 1` excludes scrambles; scrambles are `pass == 1`. Kneels carry
  neither flag.
* Kickoffs: `posteam` is the **receiving** team. Punts: `posteam` punts.
* `fg_prob` is make probability (2025 league: 976 makes vs 937.7 expected).
* **Special-teams EPA has a nonzero league baseline** (2026 W1: +0.278 per
  kickoff to the receiver, n=171; +0.257 per field goal to the kicker). Raw
  phase EPA rewards volume -- CLE ranked #4 in W1 largely by receiving seven
  kickoffs in a 10-34 loss. Rank and show `st_oa_per_game` (each phase over
  league average per attempt), not raw `st_epa_per_game`.
* The extra point after a defensive/return TD gets its own `fixed_drive`
  under the scoring team; a drive must contain a down-and-distance play.
  After that fix, final score minus offensive drive points is always a sum of
  safeties and non-offensive TDs.
* Sacks carry negative `yards_gained` in play-by-play (2025 mean -6.5), and
  nflverse stores `sack_yards_lost` **negative** too (min -77, max 0). Net
  passing yards therefore *add* it: `passing_yards + sack_yards_lost`.
  Subtracting looks right and misses every team-game that had a sack.
* Schedule scores post before nflverse publishes play-by-play; the bundle
  holds such games back with a warning so records and EPA cover the same games.
* A bundle's cutoff is never later than build time.

## Design decisions worth not re-deriving

* **No nflreadpy.** It makes its own HTTP calls, bypassing the limiter and the
  archive.
* The no-LLM guard covers the **whole package** (guards-report exempted its
  analysis layer; there is no such layer here).
* Injury parsers keep raw cell text beside every normalized value.

## Presentation decisions (Stage 5-6 review passes)

* **The rank scale is red-good / blue-cold, not green/red.** The reader is
  red-green colorblind. Two earlier palettes failed in his hands: near-white
  tints (`#edf6f1` / `#fceeec`), where a bottom-ten cell read as a good one,
  and then a teal-green/orange-red pair, where the light warm tint still read
  as green. The scale now reuses guards-report's own values verbatim
  (`--great #d22d49` -> `--gd #e8896a` -> plain -> `--poor #7aa0c4` ->
  `--bad-p #325aa8`), so both reports read the same way. `--good` and `--bad`
  drive the rank chips *and* the pass grid, so they move together. A toggle
  for two palettes was built and then deliberately removed: one scale that
  works beats two that need a click.
* Five tier steps, not two. `rank_tier` bands by share of the field
  (top/bottom tenth, then third); "top quarter vs everything else" hid the
  difference between 1st and 8th.
* **A rank rides inline beside its figure** (`<span class="rk">`), never
  stacked underneath as "18th of 37" -- that doubled every row's height and
  was rejected twice. The field size lives in the glossary instead.
* **A counting total prints a rank only when it is top-10 AND non-zero.**
  The rank threshold alone is not enough: one game in, most of the league is
  tied on zero sacks, and a tie that large lands *inside* the top ten, which
  put "0 sacks, 10th" and "0 receptions, 8th" on the page. `RANKED_COUNTS`
  lists only unambiguous production; interceptions thrown, sacks taken,
  attempts and targets carry no direction in `players.DIRECTIONS`, so
  `rank_within_position` skips them and the page can never celebrate a
  league-leading pick count.
* **"Allowed" grids shade from the defense's side.** `grid_class` and
  `lane_class` take `good_when_high=False` for them; without it a defense's
  worst cells came out red, contradicting the report's own convention that a
  defense's rank is already ordered for a defense (1st allows the least).
* **CSS specificity gotcha:** `.club dd small` (0,1,2) ties `dd.t-worst small`
  and is declared later, so it won and painted a `--faint` brown sub-line onto
  a dark blue fill. Tier rules for the club strip must be written as
  `.club dd.t-worst small` to outrank it.
* Layout: `.wrap` is 1600px (a 1180px cage forced 14-column appendix tables to
  scroll on a monitor with room), `thead th` wraps (holding "Yards per
  attempt" on one line set the column's minimum width), and `.pair` is exactly
  two columns -- these blocks come in fours and `auto-fit` orphaned the
  fourth. Verified by measurement, not by eye: 0 overflowing tables and 0 body
  overflow at 1585px, and at 375px nothing is wider than the screen.

## Card selection

* **The depth chart fills a unit by who actually plays, not by slot or rank
  order.** Cleveland week 2: the chart lists Burton at his own `fb` slot
  (6 snaps), Sampson at `rb` rank 2 (0 snaps, on injured reserve) and Sanders
  at `rb` rank 3 (18 snaps, second most on the team). Sorting by slot is
  alphabetical, so `fb` beat `rb` and the fullback took the card; sorting by
  rank would have picked the back who had not played. Only usage picks
  Sanders. `_unit_cards` sorts by `(-share, rank, slot_order)`, and rank
  breaks ties only among players with no snaps at all. The offensive line is
  the regression test: five starters near 100% must still take five different
  slots rather than stacking one.

## Stage 6: the written notes

* Three modules, wired in `render_html._notes`: `insight.voice` holds the
  wording, `insight.findings` decides what is worth saying, `insight.notes`
  says it. Nothing is generated -- every rank and rate in a sentence is the
  one printed in the table beside it, so the two can never disagree.
* **Selection is the hard half, and it is explicit.** A figure is remarked on
  only when it sits within `RANK_EDGE` (6) of either end of the league, and
  each subject keeps at most `BUDGET` findings. With forty metrics per team
  something always looks remarkable, so scanning them all and reporting the
  extreme reports noise.
* `Finding.distance` is **symmetric** about the middle of the league: 1st and
  32nd are equally far, so a team's best and worst figures compete for the
  same budget on equal terms. Ties break on the metric name, so the order
  never depends on the order metrics were computed in.
* **The picker must not use Python's `hash`.** String hashing is salted per
  process, so the same report would word itself differently on every run;
  `voice.pick` uses `zlib.crc32`. There is a test that runs the picker in a
  fresh interpreter twice and compares.
* Wording gotchas found by reading the built page, each now pinned by a test:
  `label.lower()` turned "EPA per target" into "epa per target" (`_phrase`
  leaves a leading acronym alone); `fmt.worth` signs toward the offense, so a
  defense's edge printed as "worth -7.5 pts/game" for the side that gained it
  (`_worth_unsigned`, since the sentence names the holder); and the unit
  labels run singular ("Quarterback") and plural ("Receivers") alike, so the
  health caveat carries no verb at all.
* `view.player_tables` publishes `headline_key` and `headline_kind`.
  `findings.player_findings` used to reach for `columns[1]`, which stopped
  being the headline rate once the counting columns moved in front.

## The insight engine (Stage 6, second pass)

* Four modules. `insight.grammar` handles English mechanics, `insight.voice`
  holds the vocabulary and sentence shapes, `insight.findings` decides what is
  worth saying, `insight.notes` says it. Every block of the report has a note
  builder: the game note, Team Profiles section notes, unit matchups, unit
  health, depth-chart disagreements, special teams and the player appendix.
* **Variety multiplies across three levels**: the phrasings in a band, the
  sentence templates, and a page-wide `voice.Ledger`. The ledger starts from
  the stable hash of the subject and then takes the *least-used* option, so a
  document works through its whole vocabulary before repeating any of it and
  still renders identically twice. Nine findings in one band read nine ways.
* `Scale` replaced the three hand-rolled band tables. `TEAM_RANK` and
  `UNIT_RANK` are separate because a club described in unit vocabulary reads
  "CLE is one of the better units in points per game".
* **The cross-product test is the one that matters.** The picker treats
  templates and phrasings as interchangeable, so `test_every_template_renders_
  with_every_phrasing_it_can_be_given` renders every combination and checks for
  unfilled fields, doubled articles, stranded prepositions and mid-sentence
  capitals. Most of the grammar bugs below were caught by reading the built
  page; this test is what stops them coming back.

### Grammar bugs that reached the page, each now pinned by a test

* `label.lower()` turned "EPA per target" into "epa per target" (`lower_first`).
* "3 percentile" for a percentile (`grammar.ordinal`).
* "CLE 1 game" for a count (`grammar.count_of`, words to ten).
* "CLE's quarterback **are** at 89.6%" -- unit labels run singular and plural
  alike (`grammar.verb`).
* "Cornerbacks ... **its** usual snaps" -- plural units take "their".
* "down a piece of its rotation **on** the backfield" -- English uses a
  different preposition per unit (`notes.UNIT_PREPOSITIONS`: at quarterback,
  in the backfield, on the offensive line).
* "What decides it — **I**n the passing game" -- a continued sentence must not
  open on a capital.
* "**TB is** a genuine edge" -- the special-teams phrasings describe a kicking
  game, so the phase has to be the subject, never the club.
* "35.8% **a game over average**" of a rate -- only the all-phases figure is a
  per-game margin, so the special-teams templates are split into two banks.
* "missing real snaps: 89.6% of its usual **snaps**" -- a band must not repeat
  a word its frame already supplies.
* "10th percentile **at the position**" after "among the worst **at the
  position**".
* "missing Jacob Parrish" when Parrish was only **doubtful** -- each man now
  carries his own designation into the sentence.

### Analysis fixes in the same pass

* **The depth-vs-usage threshold was wrong across units.** A share is of the
  *unit's* snaps, so a quarterback takes ~95% and a corner in a four-man room
  takes ~30% while playing every down; a flat 35% flagged every legitimate
  CB1. `depth.disagreements` now measures each player against the busiest
  player in his own unit (`RELATIVE_STARTER`), and the second direction is
  "out-snaps every listed starter in his unit" rather than "clears a bar".
* Specialists are excluded: a punter takes a small share of the special-teams
  unit's snaps by definition.
* A player the health note calls out or doubtful is not also reported as a
  chart discrepancy -- his share is light for a reason already given.
* One line per player on the depth chart: a specialist listed first at two
  slots produced two differently worded sentences about the same man.
* Labels that mean two things are qualified for the game note.
  "EPA per dropback" is both a team's own figure and what it allows, and a
  sentence lifted out of its table said only "CLE is 31st in EPA per dropback"
  -- twice, about opposite units (`render_html._disambiguated`).

## The projection seam (built before Stage 7, deliberately)

* `insight.projection` is the contract Stage 7 fills: `ProjectedGame`,
  `Driver`, `Backtest`. Nothing in `insight` knows how a model was fitted, so
  the whole prose path is written and tested against a hand-built instance
  before any model exists. Stage 7 has only to populate `data.projection`; the
  renderer already passes it and the template already renders it when present.
* **One sign convention, stated once.** Every margin is the home team's:
  positive favors the home side, matching how nflverse states a spread.
  Converting at each call site is how a report ends up confidently backing the
  wrong team, so `margin_for(team)` is the only way to flip it.
* **The honesty rule is in the type.** `market_margin` and `Backtest` are
  fields, not extras. `backtest_sentence` says plainly when the model is "no
  better than" the closing line, and a projection with no held-out record says
  so rather than going quiet -- a number with no track record is the one a
  reader most needs warning about.
* Two more scales: `CONFIDENCE` (on win probability, read whichever side the
  model likes) and `MARKET_GAP` (on the distance from the close, which is what
  says whether a projection adds anything the market has not priced).

## Glossary entries that had gone stale

Two were describing rules the code no longer ran, which is worse than no
glossary at all:

* `depth_vs_usage` still quoted the flat 35% bar after the rule became
  unit-relative; it now quotes `depth.RELATIVE_STARTER` and explains why a
  fixed bar cannot work across units.
* `cards` said the chart fills the template "in rank order" after selection
  moved to usage order; it now names the fullback-and-injured-back case that
  forced the change and quotes `select_cards.USAGE_THRESHOLD`.

Every glossary entry interpolates the constant it describes, so neither can
drift again. `notes` is now listed on every page that carries notes.

## Coverage and repetition, measured

The report went from 14 written sentences to 60 in this pass, with every
block carrying analysis:

| Block | What it says |
|---|---|
| Matchup | three-paragraph game note, and the projection when Stage 7 fills it |
| Team Profiles | a contrast per club, then a note per section |
| Offense v Defense (x2) | the matchup notes, then a note per unit section |
| Depth & Unit Health | short-handed units, then chart-versus-snaps |
| Special Teams | the phases actually worth field position |
| Player Appendix | a note per notable player, per club |

Measured on the week 2 build: 58 distinct phrasings across 75 uses, and no
two identical sentences anywhere on the page. `scratchpad/dump_notes.py`
prints every sentence grouped by block and reports both numbers; run it after
any change to the voice.

The negative bands carry the most vocabulary on purpose. A 0-1 team lands in
them repeatedly, so "poor", "below" and "worst" have roughly twice the
phrasings of the flattering bands.

## Trends: direction of travel

`findings.trend_findings` compares a unit's last three games with its first
three, each a properly summed ratio rather than a mean of per-game rates.

* **The windows must not overlap**, so a club needs `MIN_TREND_GAMES` (twice
  the rolling window) before a trend means anything. A "trend" from five games
  is largely the same games compared with themselves.
* **A defense improves by allowing less**, so its change is flipped: positive
  always means a unit is getting better, whichever side it plays.
* Early in a season there are not enough games, so the note reads last
  season's close instead and says which it is -- and a finished season takes
  the past tense. "Over 2025, CLE's defense **is** edging forward" reached the
  page, as did "a little worse **lately** over 2025"; the TREND phrasings are
  now tense-neutral and a test rejects any that anchors itself in time.

## The kicking phases are season totals

`blend.TOTAL_COLUMNS` keeps the per-phase figures out of the weighting
because a one-game total and a seventeen-game total do not mix. Two bugs
followed from forgetting that when the phase notes were added:

* The first draft said "+3.13 a game against average" of a **season total**.
* It read the current season, so in week 2 it announced "CLE's kick returns
  are 1st" off a single game -- exactly the noise the shrinkage elsewhere
  exists to prevent.

Phase notes now need `MIN_PHASE_GAMES` before they read the current season,
fall back to last season's closed span otherwise, and always name the span
they rest on. A test rejects any phase frame containing "a game".

The finding that survives is a real one: CLE's punting was 32nd in the
league over 2025, at −22.55 EPA across the span.

## Building other games is the real test

Week 2 is one shape of data. Building week 1 as of before kickoff (nobody has
played) and week 3 (Cleveland at home) each exposed bugs the week 2 build
could not:

* "Over 2025, JAX's kick coverage **is** 6th" -- the same past-tense bug the
  trends had, in the phase notes. A closed season now takes "was".
* "CLE zero games and JAX zero games into 2026" -- before either club has
  kicked off, the note now says "neither club has played in 2026 yet, so every
  weighted figure here is 2025", which is the actual point.

Both builds are worth repeating after any change to the voice:

    browns-report build --game-id 2026_01_CLE_JAX --as-of 2026-09-12T12:00-04:00 --no-live
    browns-report build --game-id 2026_03_CAR_CLE --no-live

## The injury designation is not the bucket

`UnitHealth.missing` and `.doubtful` are buckets keyed on the measured chance
of playing (under 0.5, and 0.5 to 0.95). They are **not** the NFL designations
of the same names, and printing the bucket put "Jacob Parrish doubtful (65% to
play)" on the page -- while the glossary says a doubtful player plays under 1%
of the time and a questionable one about two thirds. Parrish was questionable.

Health notes now carry each man's official `status` and his measured play
rate, which is the most distinctive thing the injury read-out knows and was
not reaching prose at all. `notes.STATUS_PHRASES` makes a designation read as
English after a name: "Dillon Gabriel on injured reserve", not "Dillon Gabriel
injured reserve".

## Reproducibility survived the ledger

The voice keeps state -- a ledger of what the page has already said -- which
is what spreads variety across a document. That state must not leak into the
output. Verified on the week 2 build with a pinned cutoff:

    browns-report build --date today --as-of 2026-09-16T04:00:00+00:00 --no-live

Two runs differ on exactly one line, the footer's generation stamp and run id;
the bundle fingerprint is identical and so are all 65 sentences.
`test_rendering_twice_writes_the_same_words` renders one bundle twice and
compares the prose, so this cannot regress quietly.

## Two lessons from the same afternoon

**Never pipe a build through `tail`.** `browns-report build ... | tail -1`
reports the pipeline's exit status, not the build's, so a crash looks like a
success with slightly short output. The week 1 build died for several commits
behind exactly that: a missing injury designation arrives from the frame as
NaN, NaN is truthy, so `status or fallback` handed a float to `.strip()`.
Check `$?` on a build, or leave stderr alone.

**Build more than one game.** Every regression in this stretch was found by
building week 1 (nobody has played) and week 3 (Cleveland at home) rather than
the week 2 report that was already open.

## A page never prints the same sentence twice

A vocabulary is finite, so on a sixty-nine sentence page the phrasings cycle
and two findings can reach the same band, the same wording and the same frame
-- which is how one sentence appeared under both "Situational EPA" on Team
Profiles and "Situations and drives" on a unit page. `voice.Ledger.remember`
records finished sentences and `notes._render` steps to another frame rather
than repeat one. Determinism survives it: two builds with a pinned cutoff
still differ on one line, the generation stamp.

## scripts/read_notes.py

Prints every written sentence grouped by the block it sits in -- which is how
a reader meets them -- and lints for the mechanical faults that have actually
reached a built page. Exits non-zero when it finds any, so it can gate a build.

    python scripts/read_notes.py                    # every file in out/
    python scripts/read_notes.py out/2026-09-20_CLE-at-TB.html

The word-repetition rule is per sentence, not per paragraph: the game note is
several sentences and each may legitimately say "against a league +0.068".

## Stage 6 closed -- three data bugs the prose exposed

Reading the Offense-v-Defense notes across three games surfaced problems in
the numbers underneath, not just the wording:

* **League baseline in week 1.** `blend.league_prior_share` took the median
  games played over clubs that *had* played. On the Saturday of week 1 that
  was the two Thursday/Friday openers, so the league baseline was 70% a
  two-game sample (red-zone TD rate 45% against 57% last season) while every
  team sat at 100% last season -- and a 22nd offense against a 24th defense
  projected as "the clearest edge on the board". The median now runs over
  every club.
* **Departed players kept their weight.** Before a club's first game its
  snap shares are last season's, so Myles Garrett (on the Rams' 2026 roster)
  was still 20% of Cleveland's defensive line and flagged as "not listed
  first anywhere". `depth.current_players` drops anyone no longer on the club
  (status CUT or RET; injured reserve stays, because it counts as missing)
  before the blend renormalizes.
* **"Sack rate allowed" for a defense.** A defense allows yards and EPA but
  forces sacks, stuffs and three-and-outs; `findings.DEFENSE_FORCES` names
  those "defensive sack rate" instead.

## Stage 7 -- projection engines (built; awaiting review)

Package `projections/`: `history` (games and passer games from the corpus,
results withheld after the cutoff), `elo`, `quarterbacks`, `scoring`,
`distribution`, `model`, `backtest`, `engine`, and `attach` (the only seam the
build touches). `cli build` calls `attach`; a projection that cannot be built
leaves the report without one and prints a warning instead of failing.
The whole walk -- 1999 to the cutoff, 7,000+ games, every held-out refit --
runs in about four seconds once the passer cache in `data/derived/` is warm.

### What the data said, and what the model does about it

* **The bar.** Closing-line margin MAE is 9.97 over 2012-25 and 9.83 over
  2018-25. The spread in `schedules` is positive when the home team is
  favored. The line is only ever the comparison, never an input.
* **Margins are not normal.** |margin| = 3 is 15.1% of games against 5.3% for
  a normal curve with the same spread; 7 is about 9% against 5%. Residual SD
  is ~13 and flat across spread and total sizes, so one SD serves every game.
  `distribution.MarginDistribution` is a smooth normal reweighted per |margin|
  by held-out residual frequencies, fitted from 2015 (the extra point moved
  back and changed 6/8-point frequencies). Totals barely cluster: plain normal,
  over/under threshold `floor(line) + 0.5` so whole and half lines agree.
* **Home field is not a constant.** About 3 points in the early 2000s, about 1
  in 2018-21. `elo` estimates it each season from the previous five seasons'
  home games (default 2.5 until 200 games exist).
* **Team strength = margin Elo in points** (k 0.08 of the error, blowouts
  capped at 21, 55% carried over an offseason). Team EPA ratings added under
  0.03 points of MAE over it held out, so they are not in the model.
* **Quarterbacks are the biggest single gain.** A change of starter is worth
  about 3 points. `quarterbacks` rates EPA per dropback above league with
  decay, shrunk toward an experience prior (a debut start runs -0.170 below
  league; thresholds at 1/3/8/16/40 starts). The spread uses each team's
  starter against its usual one (strength already prices in the usual
  starter) and the starter-vs-starter matchup.
* **Ridge on standardized features, no intercept, not centered**, so the
  drivers sum exactly to the projection and the page can list them. Spread
  features: home field, strength, QB against usual, QB matchup. Total
  features: scoring ratings, indoor, wind, combined QB.

### Held out (the Projections page prints these; this build)

| 2012-2025, 3,829 games | Model | Closing line | Coin |
|---|---|---|---|
| Margin MAE | 10.17 | 9.97 | |
| Total MAE | 10.63 | 10.51 | |
| Win log-loss | 0.624 | 0.612 | 0.693 |
| Cover log-loss | 0.706 | | 0.693 |
| Exactly 3 | 13.2% predicted | 14.5% observed | |

Season by season the model trails the line on margin in 12 of 14 years.
**This does not meet the roadmap's Stage 7 "done when" (beat the naive
baseline measured against closing lines) if the baseline is the line itself**
-- it beats the coin and a no-information margin comfortably, and it does
not beat the market. The page and the prose say so plainly.

### Disagreement is not an edge

Bucketed by |model - line|, the result landed on the model's side 49.3%,
47.2%, 54.2%, 52.3%, 49.1% and 50.6% (gaps under 1, 1-2, 2-3, 3-4.5, 4.5-6,
6+). No band clears the 52.4% break-even at -110 with any sample weight, and
the model's error is worst exactly where the gap is largest (13.2 vs 11.3 at
6+). `engine.disagreement_record` attaches this game's band; the note words
it as "a coin flip" and never as a signal.

### Bugs caught on the way

* 1999 schedules have no gametime: kickoffs were NaT, sorted after 2026 and
  259 games vanished from the walk. `history.DEFAULT_KICKOFF` fills 13:00.
* QB experience prior thresholds were off by one.
* Totals continuity: `line + 0.5` treated 41 and 41.5 differently.
* The first leak test asserted a false property (in-season rating updates
  are legitimate); rewritten to assert that no result after the cutoff can
  change any projection.
* Backtest with too little history hit `min()` of an empty list; now a clear
  ValueError, which `attach` turns into a warning.

### Wiring into the report

* New **Projections** tab before the Player Appendix: note, model-vs-market
  table, drivers, starters with ratings, exact-margin odds, held-out record,
  disagreement table, by-season table, glossary (margin_elo, qb_rating,
  key_numbers, backtest, disagreement). The Matchup page carries one line.
* Provenance: the corpus files the projection read are listed with the
  bundle's own fetches, deduplicated by (url, sha256).
* **"Close" is wrong before kickoff.** Every build runs before the game, so
  the schedules line is the current market line. The note, table headers and
  glossary say "market line"; only the held-out record (real closes) says
  "closing". A test fails on any "closed"/"the close" in the note. Note that
  a rebuild of a past game as of an earlier cutoff still reads today's
  schedules file, whose line is by then the close.
* When model and market favor different clubs the note says so
  (`voice.MARKET_SIDES_TEMPLATES`).
* Driver sentences say "2.0 points of that", so they sit directly after the
  margin, before the total.
* Prose fixes from reading three games: "across 169 games held-out games";
  backtest sentence in present tense for a finished span; health template's
  "their usual snaps" after "at cornerback"; Team Profiles section notes
  printing "EPA per dropback is a glaring weakness for CLE" for the offense
  and the defense (the section notes now read the same qualified labels:
  "EPA per dropback allowed", "Defensive hit-or-sack rate").
  `scripts/read_notes.py` also flags a noun repeated one word apart.
* Layout: driver labels and this page's numeric headers wrap; tighter cell
  padding under 760px. Zero horizontal scroll at 1280 and 800; zero table
  scroll at 375.

### Network suite

`test_render_network` attaches the projection (reading the real corpus, not
re-downloading 319 MB) and checks the printed projection against the
computed one. `test_browns_club_site_parses` skips when clevelandbrowns.com
is between weekly reports (injury-report shell present, no tables, seen
Wednesday 9am ET); a redesign that drops the shell still fails.

## Stage 7 -- player projections

`projections/players.py`: passing, rushing and receiving yards, receptions,
anytime touchdown, for the offensive card players not ruled out. Wired
through `attach` (after the game projection, whose held-out margins and totals
are the player model's game context -- never the market) and printed as a
Players section and a held-out record on the Projections page.

### What the data said

* **Box scores from pbp reproduce nflverse `stats_player_week`** exactly for
  attempts, completions, targets, receptions, carries and TDs; yards 99.7%
  (laterals). **Who played comes from snap counts** (pulled 2013-2022 this
  session; 2012 is empty upstream), so a player on the field with no touches
  is a zero. PFR id -> GSIS id via `players` loses ~0.2% a season.
* **A single player-game is mostly noise.** Held out 2016-2025, against the
  player's own unshrunk 16-game weighted average:

  | Market | Games | Model median MAE | Recent average | Gain | In 80% range |
  |---|---|---|---|---|---|
  | Passing yards | 5,456 | 64.4 | 66.6 | 3.3% | 80.3% |
  | Rushing yards | 11,840 | 19.2 | 19.9 | 3.6% | 78.8% |
  | Receiving yards | 31,697 | 20.9 | 21.8 | 4.2% | 79.8% |
  | Receptions | 31,697 | 1.54 | 1.60 | 3.8% | 89.7% (whole-number ranges, both ends) |
  | Anytime TD log-loss | 31,697 | 0.526 | 0.553 position rate | 4.9% | |

* Biggest single gain: **aim at the median** (quantile regression), not the
  mean. Then last game's snap share, implied team points and margin (trailing
  teams throw ~2.5 yds more per point), opponent allowance by position group.
  Usage x efficiency adds a little beside a recency average; neither beats the
  other. No props history is free, so the bar is the recent average, not a line.
* **Quantile regression is calibrated** out of sample (receiving 10.6/25.2/
  49.4/74.8/90.4% at the 10/25/50/75/90 lines). Fitted by a smoothed pinball
  loss in scipy (matches statsmodels to three decimals of MAE; statsmodels is
  not a declared dependency).
* **TD**: logistic on logit recent scoring rate, log red-zone opportunities
  (inside the 10), log touches, snap share, implied points, position. Top
  decile runs ~4 points under what happened (46% vs 50%); the page prints the
  calibration table.

### Bugs caught on the way

* **Leak**: yards-per-target was shrunk toward a league rate over all finished
  games. The leak test (rewrite one mid-season week, assert no earlier feature
  moves) failed; rates now come from earlier seasons only
  (`earlier_seasons_rate`).
* Receptions fitted directly: 80% range held 71%. Fixed by jittering the count
  (Machado-Santos Silva) -- then the tails were still pulled in (10th pct held
  16%) because the loss smoothing width was a fixed 1 unit; it now scales
  with the outcome's spread.
* A floor at zero pushed rushing's 10th percentile off (13% below); only
  receiving yards keeps a zero floor (a -1 median for a blocking TE was a
  linear fit extrapolating).
* One-game rookies leaned entirely on one game: shrink toward the position's
  output at the player's snap share, weighted as 2 games (tested 2/4/8; 2 cut
  short-history receiving MAE 21.0 -> 20.4, rushing 18.8 -> 18.1).
* The baseline briefly read the *shrunk* level, flattering the model; it is
  the raw recent average again.
* Card status can be NaN, not None: crashed the week-1 build on `|lower`.

### Cost

About 10 s per build once warm (box scores cached per pbp sha in
`data/derived/box_*.parquet`; the 200-fit backtest cached as
`player_backtest_<key>.json`, keyed on MODEL_VERSION, span, and the finished
rows -- bump MODEL_VERSION when a feature or fit changes).

### Layout

Two club tables side by side only above 1000px (`.pair.stack-early`); the
calibration table is one row per tenth. Zero table scroll at 1280, 800 and 375.

### Still open

Rest, travel and weather beyond indoor and wind are untested as game-model
features. Anything betting-facing (prop lines, edges, CLV) is Stage 8.

## Stage 8 -- betting page and credit guardrails (in progress)

Review of Stage 7 (2026-09-16): the user accepted the bar ("trails the market,
says so") and moved cover/over probabilities off the Projections page to this
one. They asked whether Stage 8 would strain the shared Odds API quota; it
was built around not doing so.

### The quota, as measured

One free key (500 credits/month) is shared with guards-report. On 2026-09-16
the free `/sports` call reported 32 used, 468 remaining. This repo has **no
ODDS_API_KEY in its .env yet** -- the user adds it; builds run without it and
say so.

* **Game lines cost nothing.** nflverse `schedules` carries spread, total and
  moneyline with prices (`home_spread_odds`, `away_spread_odds`, `over_odds`,
  `under_odds`), refreshed every few minutes. These four columns were added to
  `history.GAME_COLUMNS`.
* **Props cost up to 5 credits a pull** (one per market, region `us`, one
  event): `player_pass_yds`, `player_rush_yds`, `player_reception_yds`,
  `player_receptions`, `player_anytime_td`. The `/events` lookup is free and
  returns `x-requests-remaining`, so every paid call is preceded by a free one.

### Guardrails (`odds/budget.py`, `odds/capture.py`)

In order: no key -> no request; a snapshot that already exists for this
(game, window) -> no request at all, not even the free one; kickoff passed ->
refuse; this report's month spend + cost > MONTHLY_CAP (120) -> refuse;
remaining unknown -> refuse; remaining - cost < RESERVE_CREDITS (100) -> refuse.
Windows count back from kickoff: midweek >= 60h, late-week 6-60h, pregame
0.5-6h, close < 0.5h -- at most 4 pulls, 20 credits, per game. The cost is
logged to `data/odds/pulls.parquet` before prices are parsed. The key never
reaches a stored URL (tested). Only live builds capture; `--no-live` and
rebuilds of old reports never spend and never write a ledger row, and read
only the snapshot captured at or before their cutoff.

### Ledgers

* `data/odds/game_lines.parquet` (`betting/lines.py`): every live build logs
  the **whole week's slate** -- `engine.slate` projects every unfinished game
  of the week from one fit, identical to `engine.project` per game (tested to
  1e-6 on real week 2). The Browns alone would never reach the 200 games CLV
  needs; the league reaches it inside a season. One row per (game, window),
  first write wins, `observed_at` is the schedule file's fetch time. Scored
  once per game from its earliest row: movement toward the model, and the
  model's side against the close.
* `data/odds/prop_ledger.parquet` (`betting/props.py`): priced props from one
  named book (first of draftkings, fanduel, betmgm, williamhill_us,
  betrivers). Graded from the last pre-kickoff snapshot against box scores;
  a player with no snap row is void; an exact whole-number line is a push. A
  market is measured at 300 graded lines.

First real live build (2026-09-16): 16 week-2 game rows logged (Thursday's
game in late-week), 0 credits, second build logged 0.

### Verdicts (`betting/verdict.py`)

No stake is ever sized in this stage. A side the model rates below its own
price's break-even is refused on that ground. Spreads are then judged on the
held-out disagreement record at this gap (49.1% at 4.5-6 against the price's
break-even), totals on held-out MAE vs close, moneylines on held-out log-loss
vs market -- all "No". Props are "Not measured: N of 300" until graded. A
"Clears its record" verdict needs held-out *and* live records to beat the
price.

### Page

"Not Gambling Advice" tab after Projections: summary, game lines (price,
model, book's belief with margin removed, break-even, verdict and reason),
props, graded-lines and closing-line records, and the credits panel. On a
phone each verdict's reason takes a full-width row under its prices.

### Still to do in Stage 8

Nothing in this stage has seen real prop prices yet: the key needs adding to
.env. Everything else waits on the ledgers filling.

## Stage 9 -- app, schedule and deploy (built; not yet deployed)

Decisions (user, 2026-09-16): link behind a token like the Guardians app;
scheduled builds **only** Friday evening and a closing snapshot ~15 minutes
before kickoff; no notifications.

### App (`app/main.py`, `app/index.html`, `app/schedule.py`)

* Token middleware as guards-report: `?k=` sets a year-long `browns_token`
  cookie; header `x-access-token` for the scheduler. Unset token = open (laptop).
* Page: next game with both slots and their runs, Build now (live build, SSE
  progress, one build at a time), report list, credit budget.
* `POST /api/tick` (Cloud Scheduler, every 15 min 8am-midnight ET): finds the
  next game, asks `schedule.due`, runs the slot and **holds the request open
  until it ends** -- on Cloud Run the in-flight request is what keeps the
  instance and the build alive.
* Slots: evening opens 19:00 ET on the Friday before (Sat/Sun/Mon games) or the
  evening before (Tue-Fri games), closes 2h before kickoff (a missed Friday
  catches up Saturday). Close is kickoff-25 to kickoff-5: every 15-minute tick
  cadence lands in it. Each slot runs once per game; a run left "started" (a
  killed container) retries after 45 minutes. Log: `data/schedule/runs.jsonl`.
* Close runs `props` (seconds) **before** `build` (minutes), so a slow build
  cannot push the snapshot past kickoff; if a manual build is running, the close
  tick still takes the snapshot alone.
* CLI: `browns-report props` (snapshot only, all guardrails), `serve`. `build`
  now prints a line per stage so a phone does not watch a blank log.

Verified locally in the browser pane: status page at phone width, Build now ran
a real live build end to end (~35 s) and opened the report, a real tick call
returned `{"ran": null}` on a Wednesday.

### Deploy (`Dockerfile`, `scripts/deploy.cmd|.sh`, `scripts/seed_bucket.cmd`)

* **Private bucket of its own, not the Guardians bucket.** Checked 2026-09-16
  with application-default credentials: `guards-report-ham-and-frank` grants
  `roles/storage.objectViewer` to `allUsers`. A Browns report stored there
  would be readable at a storage.googleapis.com URL without the token. The
  deploy creates `browns-report-<project>` with uniform access and public
  access prevention, refuses to deploy if allUsers can read it, and grants the
  default compute service account objectAdmin. The Guardians bucket was not
  changed (its public read may be intentional for its share links).
* **Request-based CPU billing (`--cpu-throttling`), unlike guards-report.**
  With always-on CPU a 15-minute tick keeps the instance warm forever: 2 vCPU +
  4 GiB all month is ~$100. Every build here runs inside an open request (the
  tick's own, or the phone's event stream), which is when CPU is allocated.
  Expected cost is a few dollars a month of tick cold starts.
* `--max-instances 1` so the in-process one-build lock holds; 4 GiB memory and
  3600 s timeout carried over from guards-report's measured failures. Scheduler
  attempt deadline 1800 s (the maximum): a scheduled build must finish in 30
  minutes -- unmeasured on Cloud Run for this report.
* The bucket holds the corpus, caches, snapshots, odds logs, ledgers, run log
  and reports (`DATA_DIR=/gcs/data`, `OUTPUT_DIR=/gcs/out`), so the credit
  guardrails survive restarts. `seed_bucket.cmd` rsyncs local `data/` up once
  so the first cloud build does not re-download 340 MB.
* Wheel checked: `app/index.html` and `report/templates/report.html` ship.

### To deploy (the user's steps; gcloud is not logged in on this machine)

1. `gcloud auth login`
2. `.env` in this repo: `GCP_PROJECT=ham-and-frank-67`, `ODDS_API_KEY=...`
   (optionally `ACCESS_TOKEN=...`; otherwise one is generated and printed).
3. `scripts\deploy.cmd` (enable `cloudscheduler.googleapis.com` if it asks).
4. `scripts\seed_bucket.cmd`
5. Bookmark the printed `.../?k=<token>` link.

Unverified until deployed: build time and memory through the bucket mount on
Cloud Run, and that request-based CPU keeps a phone-started build running.

## Stage 9 -- deployed (2026-09-16), and what the first day found

Live at `https://browns-report-7my4623nmq-uc.a.run.app` (token-gated), revision
00005, private bucket `browns-report-ham-and-frank-67` seeded (357 MB),
scheduler `browns-report-tick` enabled. Cloud Scheduler API was enabled for the
project during deploy. A cloud build takes about 45 seconds.

* **First deploy went up with no token.** `deploy.cmd` quoted the interpreter
  inside `for /f` usebackq backticks; cmd mangled it, the token came back empty
  and the script carried on. The service answered anyone for ~10 minutes
  (brand new, nothing ran). Token set on the service and scheduler; both scripts
  now refuse to deploy without one. Redeploys pass `TOKEN=` in the environment
  until the user adds `ACCESS_TOKEN` to `.env`.
* **A live build hid its own snapshot.** Cutoff fixed at build start, snapshot a
  minute later, read "at or before cutoff": 5 credits, 229 prices, none shown and
  no prop-ledger rows. Live builds now read to `now`; rebuilds still stop at the
  cutoff. The next build reused the snapshot (0 credits) and wrote the ledger.
* **One line per player and market.** Two books at different lines gave two rows
  (one game counted twice when graded). Now the most-preferred book's evenly
  priced main line only: 31 rows became 23.
* **Props table crashed on first real render** -- `stamp` is a Jinja filter, not
  a global; nothing had rendered the table. The network render fixture now seeds
  a snapshot.
* **Analysis as cards** (user, 2026-09-16: bullets "can easily be passed over as
  sub-context / methods"). Every note block is a `.read` card: label, optional
  subheadings where two note lists belong together, paragraphs at reading size.
  `read_notes.py` and the render tests parse the cards.
* **"Record says"** (user: CLE +8.5 showed Model 69.6%, Needs 52.8%, verdict No
  citing 49.1% -- "I don't follow"). The decision number is now shown: for a
  spread the held-out cover rate of the model's side at that gap (or its
  complement), for totals and moneylines the book's belief (the market beat the
  model held out). The reason names model, record and break-even in one sentence.

## The analysis rewritten as a story (2026-09-17)

The reader's verdict on the old notes: the "direction of travel" lines were
worth nothing, the writing should tell the story of the game (what each team is
good and bad at, and where those overlap) rather than recite figures, and the
em dashes had to go.

* **Removed:** the trend notes (last season's first three games against its
  last three: stale, noise, bare EPA), the per-table section notes, the
  contrast notes, the unit-stat notes, the "What to watch" list, and the
  phrasing banks and sentence builders behind them (`voice`, `notes`,
  `findings` pruned to the projection and prop prose they still serve).
* **Added `insight/story.py`.** Figures are grouped into football themes
  (scoring, throwing, running, protection, turnovers, third down, red zone on
  offense; the mirror on defense; special teams and penalties). A theme is a
  strength inside 8 ranks of the top, a weakness inside 8 of the bottom; each
  side tells its two most extreme of each. A theme's plain-units figure is shown
  only if that figure's own rank is in the same third, otherwise just the rank.
  No EPA value is ever printed; efficiency speaks through rank or points a game.
  Ranks say "in the league" once per sentence.
* **Where it shows:** the Matchup card (both teams' margins, the two matchups
  most likely to decide it with what they are worth, who is missing, how thin
  the sample is); Team Profiles (each team's identity); each offense-vs-defense
  page (every phase as one side's strength or weakness meeting the other's);
  Depth (who is missing with the share of the position lost, each designation
  explained once; starters who barely play, grouped per club); Special teams;
  players against their position by percentile. Clubs are named by city.
* **No em dashes anywhere in the prose or the app.** `scripts/read_notes.py`
  and the render tests now fail on an em dash or a bare `±0.xxx` figure.
* **Found on the way:** Wednesday's practice report brought players with no
  game designation ("Unspecified") and missing injury text; NaN is truthy in
  Jinja, so `or '–'` printed "nan" in the injury table and depth-chart chips.
  Both go through `missing()` now, and "Unspecified" is never a chip or a
  "questionable" in prose.

## 2026-09-20/21: closing-build crash, and the projection audit

**Closing build crash (Sunday 12:45 ET).** The props snapshot succeeded (579 prices,
5 credits); the build died on one nflverse injury row (Noah Igbinoghene, CLE,
Questionable, no practice status) whose empty cell arrived as NaN, which is
truthy. Fixed in `sources/injury_reports.as_published` and
`metrics/injuries.from_weekly_file` (commit 3912ad3). The closing report was
rebuilt locally as of 12:55 ET from the bucket's snapshot and uploaded; the
run log still honestly records the slot as failed. The failed job's output
lives only in the app's memory (`/api/events/<run_id>`) until the instance is
reclaimed.

**Projection audit against the Guardians handoff doc** (commit 2ae7d95):

| Check | Finding | Action |
|---|---|---|
| Feature never reaches the fit | Game fit reads its feature tuples directly; every player feature present, varied, ~97% filled on 85,848 real rows | none needed |
| Train/serve: wind | Trained on recorded wind, always served 8 mph (unplayed games have none). Known wind worth 0.034 pts total MAE (se 0.013) | serve NWS kickoff-hour wind |
| Train/serve: retractable roof | Blank before kickoff, read as open air; stadiums close 89% of the time | stadium's as-of closed share |
| Rebuild leak | Rebuild as of before kickoff read measured wind/temp/roof | withheld until finished |
| Cosmetic-transform leak | QB league baseline was the whole season's average | as-of baseline; invariance test |
| Constant asserted as measured | DEFAULT_WIND 8.0 = median recorded open-air wind 1999-2025 (95% recorded) | provenance written in |
| Cache keyed by name | Box/passer caches keyed on source only; player backtest on outcomes only | keyed on columns + builder code + features |

Held-out 2012-2025 after the leak fix: spread 10.1662 (was 10.1658), total 10.6308
(10.6294), win log loss 0.6237 (0.6236). Leak worth ~0.001: negligible, now honest.

**Oracle** (`backtest.oracle`; was `ceiling`, and the old reading was wrong, see
2026-09-30 below): home-team baseline 55.6%, leave-one-out oracle 64.3%, model
65.1%, closing line 66.4%.

**Power.** Model vs close: spread MAE +0.20 (se 0.039); pick accuracy -1.3 pts
(se 0.56) on 3,816 games. A +0.3-pt accuracy gain would need ~87 seasons to
detect; grade on MAE/log loss and pre-register variants.

**Per-team home field: do not fit.** Pooled residual home edge per team: observed
sd 0.86 pts vs 0.95 expected from sampling alone, true spread 0, shrinkage 0,
max |z| 1.78 against a Bonferroni 3.19 (35 franchise codes). Denver +1.2, z 1.48.

**Next levers (untested):** a drive- or possession-level model (far more data per
season than 272 games); game-script censoring for totals and props (garbage time,
kneel-downs); the QB served is nflverse's listed starter, trained on who actually
started.

Deployment gotcha: `scripts/deploy.sh` fails under Git Bash (MSYS rewrites
`/gcs`; `MSYS_NO_PATHCONV=1` breaks gcloud's launcher). Use `deploy.cmd`, which
reads ACCESS_TOKEN from `.env`.

## 2026-09-21: drive-level model -- tested, not adopted

`projections/drives.py` rates each team per drive (offense and defense against an
as-of table of what each starting spot is worth, plus a field-position rating),
with garbage time as a variant. The test was pre-registered in
`scripts/experiments/drive_model.py` and committed (a09fd8c) before it ran: 12
variants (rate x garbage time x add/replace), tuned on 2012-2015, one confirmation
run on 2016-2025, adopt only at z >= 2.

The current model beat every variant in the tuning window on both targets
(spread 10.554 vs best 10.559; total 10.753 vs best 10.763), so the rule stopped
it there. Replacing Elo with drive ratings cost 0.4 points of spread error.
Dropping garbage time hurt every variant slightly. Result file:
`scripts/experiments/drive_model_result.json`. Nothing in the report changed.

Reading: at game level, points-per-game Elo plus quarterback ratings already carry
what drive ratings measure. If the drive grain pays anywhere it is more likely in
the *shape* of outcomes (a possession simulation for key numbers, totals and
player props under game script) than in the mean -- a separate, pre-registered test.

### Correction and the possession simulation (2026-09-21, later)

**Drive-table bug.** After a return touchdown the try's row names the scoring
defense as `posteam`, so about 47 drives a season came out worth -20 to +105.
Scores are now read from the drive's own offense on every row. The drive-rating
test was rerun unchanged on corrected data: same verdict (one spread variant edged
tuning 10.5525 vs 10.5536, then lost in confirmation, +0.001, z -0.4). Drive
ratings alone now trail Elo by ~0.07, not 0.4.

**Possession simulation -- adopted for cover and over prices; not for props.**
`projections/simulation.py` plays each game drive by drive (4,000 times), drive
outcomes and volume drawn by state (half / Q3 / Q4+ x offense margin bucket) from
the five seasons before, each team tilted to the game model's projected points.
Pre-registered in `scripts/experiments/possession_simulation.py` (commit 900d836)
before it ran. Results (`possession_simulation_result.json`):

| Market, 2016-2025 | Current | Simulation (recentred) | Coin flip | z |
|---|---|---|---|---|
| Over at the closing total (2,738) | 0.6993 | 0.6969 | 0.6931 | 2.46 |
| Cover at the closing spread (2,696) | 0.7080 | 0.7030 | 0.6931 | 4.33 |

Adopted in `engine.project` (`priced_by = "simulation"`) when drive rows are
supplied, which `projections.attach` always does. Both methods remain worse than a
coin flip at the close: the simulation is less overconfident, not sharper. Win
probability and key numbers were not tested and still use the margin distribution.
The betting page's under now leaves out the push on a whole-number total.

Props: adding each team's simulated game-script volume to the player model made
rushing (z -2.6) and receiving yards (z -2.1) worse and helped nothing; not
adopted. The player model's projected margin and implied points already carry
the script.

Known simulation limits: drive index as the clock; sudden-death overtime up to
four drives; lopsided or very low projections drift up to ~3 points before
recentring; simulated spread (~15 pts) is wider than real (~13.3).

### Run logs, retry and rebuild (2026-09-21, revision browns-report-00010)

- Every run prints each line as `[<run_id>] line` to Cloud Run's log and saves `data/schedule/logs/<run_id>.log` in the bucket (`/api/log/<run_id>`, token-gated).
- A scheduled run retries its failed step once while its slot is open (`MAX_ATTEMPTS = 2`); the props snapshot is never retaken. Transient failures only: a bug fails twice.
- `/api/rebuild/<run_id>`: a failed slot with no report is listed on the page for any game and can be rebuilt as of the slot's close (`build --game-id --as-of`), reading the snapshot it took and spending nothing. Not live, so no kickoff forecast (typical wind).
- Sunday 2026-09-20's hand rebuild is recorded in the live run log as run a1b2c3d4e5f6 (`rebuild_of` e0b616f11e95); the failure entry is untouched.
- Checked end to end in the browser against a scratch data folder: banner, log link, rebuild, banner cleared.

## 2026-09-30: second handoff doc applied

**The oracle leaked, and was never a ceiling.** `backtest.ceiling` picked the team
with the better full-season point differential, which contains the game being
judged: in a 17-game season that is a fourteenth of the record. Now
`backtest.oracle` plus `backtest.season_quality`, each game left out of its own
record. Leaky 69.5% against a fair 64.3%: the leak was worth 5.2 points, where
baseball's was 1.9. **Our model (65.1%) beats a fair oracle.** The earlier claim
that the model captured 68% of a ceiling was wrong and is deleted.

**Team strength is not saturated** (`scripts/experiments/saturation.py`). Handing
the model the oracle's rest-of-season quality takes held-out spread error from
10.166 to 10.047 (z 3.38, 3,829 games), about 60% of the 0.193 still between the
model and the closing line. Baseball found the opposite. So a better rating system
is still worth building here: opponent-adjusted unit ratings are the obvious
candidate, and this is the number any such work has to beat.

**Simulation shape: measured, nothing adopted** (`scripts/experiments/simulation_shape.py`,
pre-registered 05cd8b0, result JSON beside it). The simulation is 17% too wide
(margin scale 0.853 measured on 2012-2015, in-window optimum 0.870) and misses the
key numbers (needs 1.64x the mass on 3, 2.37x on 7; real rates 14.7% and 8.5%).
Correcting either loses: keys won the cover tuning window then lost confirmation
(z -1.8), scaling lost tuning on covers and overs, and the moneyline gain was
z 1.0 against a bar of 2. Production pricing is unchanged.

(The pooling-trap explanation first written here was wrong; the diagnostics below
measured it at 1.3% of drive variance.) Note the
script's moneyline baseline is NaN in 2012-13 (the probability layer needs two
prior seasons), which made the tuning comparison for that market vacuous; the
confirmation run against the real layer still said do not adopt.

### Why the simulation's shape is wrong (2026-09-30, diagnostics only)

`scripts/experiments/possession_dependence.py`, on 2012-2025. Nothing adopted.

| Measurement | Result |
|---|---|
| Between-game share of drive-points variance | 0.116 of 9.099 (1.3%): the pooling trap is not the cause |
| A drive against the same team's next | r = +0.033 (78,094 pairs) |
| A drive against the other side's reply | r = -0.033 (81,923 pairs) |
| First half against second, same team | r = +0.020 (7,658 team-games) |
| Drive count against points per drive | r = -0.375; count against game total r = +0.009 |
| The two sides' scores | r = -0.031 across games; within a matchup, about +12 points squared of shared movement |

Possessions are effectively independent, as baseball found and against what the
handoff expected for football. What the simulation lacks is a shared per-game
factor (which narrows the margin) and a drive count tied to the scoring rate (it
draws them independently). Those two together, pre-registered, are the next shape
attempt if there is one.

Settled quantities, simulation against reality on 600 games: a team under 10 points
0.084 real against 0.100 simulated; total under 30, 0.112 against 0.145; total over
50, 0.346 against 0.366; margin of exactly 3, 0.144 against 0.068; of exactly 7,
0.086 against 0.046.

### Availability as a state feature (2026-09-30): the nearest miss, not adopted

`projections/availability.py` counts each player ruled out by the share of his
unit's snaps he had been taking (doubtful 0.85, questionable not at all), from
nflverse's weekly injury file joined to snap counts through the id crosswalk.
Injuries for 2013-2022 were pulled into the corpus for this.

Pre-registered (f0a52ef) before running. Held out 2016-2025, 2,761 games:

| Variant | Tuning 2013-2015 | Confirmation |
|---|---|---|
| Production | 10.4132 | 10.0163 |
| + availability edge | 10.4119 | **9.9965** (-0.0198, se 0.0111, z 1.78) |
| + offense and defense split | 10.4222 | not run |

z 1.78 against a bar of 2, so not adopted. It is the largest gain any candidate
has produced, and would sit 0.023 from the closing line (9.9736). Settle it with
more games, not more variants, and check the serving value first: training reads
a finished week's injury file, while a Friday build reads it before the inactive
list exists. 75% of games since 2013 have somebody ruled out, averaging 0.95 of a
team's snap share.

## The slate report (2026-10-02)

Every game of a week, one condensed page each, built inside this repo from the
same engines as the preview. The owner's brief: one page per game, the whole
projection read-out, book spread, moneyline and total with no verdicts, player
estimates as medians rather than priced props, sections that collapse, and no
new data work. The handoff doc it was built from:
https://claude.ai/code/artifact/f991e206-15e1-4c5b-968f-452fdd979474

Run it:

```
browns-report slate [--as-of 2026-10-04T12:00-04:00] [--game-id ...] [--no-live]
```

Output is `out/slate/{season}-wk{week}/`: `index.html` plus one
`{away}-at-{home}.html` per game.

### The split that makes it affordable

A projection, a bundle and a metrics pass each divide into a league-wide half
that every game of a week shares and a per-game half that does not. All three
were split, each with the single-game path left working and a test pinning
parity:

* `engine.fit` / `engine.project_one` -- one feature walk and one backtest for
  the week; `project_one` still refits the spread and total at each game's own
  index, so a slate figure equals projecting that game alone to 1e-12. The fit
  is cut at the earliest game of the week, which is why a Thursday result
  stays out of Sunday's record.
* `preview.load_league` -- the corpus reads, with the cutoff carried on them;
  a bundle refuses a shared read taken at a different moment. Three bundles:
  3.6s alone, 1.3s shared, identical fingerprints.
* `team_report.build_league` -- classified plays, windows, opponent adjustment
  and every league-wide player table. Two games: 30.4s alone, 15.3s shared,
  zero differences.
* `players.feature_frame(targets=[...])` -- one frame carries every game's
  candidates and the player models fit once for the week. A `Candidate` now
  names its `game_id`, and a nameless one in a multi-game frame is an error,
  not a guess at which game he is in.

**Week 4 of 2026: 15 games built and rendered in 92 seconds.** A naive loop
would have refit the player models fifteen times for the same answer.

### What the pages hold

Nine `<details>` sections, so they fold without JavaScript and `#s-proj` opens
a page at its projection: the game (records, the story, the strip), the
projection (model and market, drivers, starters, key numbers, intervals), the
posted lines, unit matchups, team stats, who is out, player estimates, the
held-out record, and the audit. The preview keeps what the slate leaves out:
pass grids, run lanes, special-teams phases, trend series, the appendix.

**The lines are stated, never judged.** Price, break-even, the book's belief
with the margin removed, our number. A favorite's cover probability is read
from the favorite's side: reading the home side for an away favorite prints a
number that is confidently backwards, which a test now pins.

### Shared stylesheet

The CSS moved to `templates/_style.html`, included by `report.html` and both
slate templates, so one mobile contract serves both reports. The narrow rules
that were keyed to the preview's tab ids (`#pproj`, `#pbet`, `#pplayers`) now
also answer to `table.tight`, which slate tables carry. Measured in the
browser pane at 375px: 15 tables on a slate page, none scrolling, no page
overflow; the rebuilt preview still has zero of 85 scrolling.

### Bugs the league-wide pass found, all of them latent in the preview

* **ESPN injury snapshots were all keyed "game"**, so capturing a second game
  overwrote the first. Keyed by game id now; the old key is read as a fallback
  **only for a Cleveland game**, because every snapshot under it was taken for
  one, and an unconditional fallback put a source in another club's audit that
  the page never used.
* **nflverse depth charts carry rows with an ESPN id and no name**: 980 of
  594,789 in 2026, across 22 clubs including Cleveland. NaN is truthy, so the
  row passed `name or ""` and crashed `match_key` on `float.replace`.
  `depth.listed` drops them; `match_key` answers "" for a nameless player.
* The audit table rendered **blank cells**, because the template read keys the
  view does not publish and Jinja renders a missing key as nothing.
* Each page listed a **different set of corpus files**, because provenance was
  taken per page from a corpus that accumulates. A build takes it once.
* The record section repeated the projection note's closing sentences.

### Still to do

Stage 5 of the handoff's build order: the Sunday and Thursday slots in
`app/schedule.py`, the app's own link to the slate index, share links and run
logs. The build and the pages are done and committed; nothing is deployed.

## The slate deployed (2026-10-03)

Live on the same service as the preview, `browns-report` in `ham-and-frank-67`,
at `https://browns-report-7my4623nmq-uc.a.run.app`, token-gated as before.
Nothing new was provisioned: same container, same private bucket, same
scheduler job.

### How it runs

* **One tick serves both reports.** `/api/tick` runs a preview slot if one is
  due and a slate slot otherwise, so Cloud Scheduler still has a single job at
  `*/15 8-23 * * *` Eastern.
* **The slate's slots are Thursday 17:00 and Sunday 08:00 Eastern**, each open
  twelve hours and each shutting twenty minutes before the first game it still
  has to project. A London week shortens Sunday's window to 8:00-9:10, which
  still holds four ticks and a build that takes under three minutes.
* **Slots are anchored to the week being built, not to the clock.** A week is
  named by its Sunday, with Thursday three days before it. Anchoring on "the
  most recent Thursday and Sunday" put a Friday build's Sunday window on the
  Sunday already played, five days shut.
* The page carries a slate card (week, games, both slots, open and share) and
  a **Build this week's slate** button beside the preview's.

### Measured on the deployed service, 2026-10-03

* A slate build started from the page: **159 seconds** for 15 games, snapshots
  and all, writing `/gcs/out/slate/2026-wk04/`.
* Memory, measured locally on the same work: **0.87 GiB** against the
  container's 4 GiB.
* Credits spent: **none**. The slate asks no odds API for anything.

### Sharing a week

A week is shared whole, not page by page: one game's link would be useless,
since its first link is back to the index and the index's links are to the
other fourteen. The signature covers the week, and the first page sets a
cookie scoped to `/share/slate/<week>/`, because the pages link to each other
with relative hrefs and a relative href carries no query string.

Checked against production from a session holding nothing else: the link opens
the index (15 games linked) and a game page through a relative click, while
the app itself, a preview report, another week, `/api/status`, `/api/tick` and
the build button all answer 404.

### Traps this stage paid for

* A finished build published only its filename, so the slate's
  `slate/2026-wk04/index.html` sent the reader to `/report/index.html`.
  `_relative_output` names a report the way a URL does.
* The app's own tests reached the real corpus through the new status call,
  which is a download inside an offline suite. Every app test now says what
  week it wants; the file runs in 0.9s rather than 3.7s.
* `{name}` in a route does not match a slash: the report, share, download and
  api/share routes take `{name:path}`, and the page encodes each path segment
  rather than the whole name, because `%2F` is refused by some front ends.

### Still open

Nothing in the build order. The model work the earlier handoff left
pre-registered (availability, a shared per-game factor in the simulation, the
quarterback serving mismatch) is the next thing worth doing.

## Built for the phone (2026-10-03)

The owner reads this on a phone first, and reported the week index running off
the screen with nothing to scroll. The cause was not width: it was that the
narrow layout **hid** the two totals and the disagreement, and a hidden column
is worse than a scrolling one, because there is nothing to scroll to and no
sign anything is missing.

### The rule this settles

**A narrow screen moves a figure; it never loses one.** Every column dropped
below the breakpoint reappears under its own row:

* the week index carries "Total 49 model · 47.5 market · 4.1 pts apart, toward
  WAS" under the matchup,
* the posted lines carry "needs 51.2% to be worth the price",
* the player record carries its sample and its gain.

The full club names go the other way, marked to show only on a wide screen:
"Indianapolis Colts at Washington Commanders" under "IND at WAS" wraps to four
lines in a phone's first column and says nothing the row has not.

### What changed

* `phone-drop` moves from 480px to **560px**. Between 481 and 540 the index
  kept all eight columns in a box too small for them, which is where a
  foldable, a split screen and a phone with display zoom all land.
* Below 360px the boards take a notch off their type and padding.
* `.scroll` paints its shadows against the scroller, so an edge shadow appears
  only while there is more table past it and both vanish once it fits. Where a
  table still cannot fit, at a large accessibility text size, it says so.
* **The app's own page had tables with no scroll container at all**, so a row
  wider than the screen was simply cut off. Below 560px each row is now its
  own block with the column name on the cell, which cannot overflow at any
  width or text size. It was also missing `text-size-adjust`, which the
  report's stylesheet has always set, leaving a mobile browser free to inflate
  its text and widen a table for reasons nothing in the CSS explained.

### Two CSS traps, both of which cost a build each

* **`small.sublabel` is (0,1,1) and quietly outranks a bare class.**
  `.rowextra` and `.clubnames` did nothing at all until they were written as
  `small.sublabel.rowextra`. The symptom is a rule that is plainly in the
  stylesheet, plainly inside a matching media query, and plainly ignored.
* **Holding numeric headers on one line is what pushes a table off the
  screen.** Adding `white-space:nowrap` to `th.n` to tidy the index's columns
  reproduced the very fault being fixed. The values stay on one line; the
  headers wrap. This is the third time this repo has learned it.

### Measured

Across the index and four game pages at 320, 360, 390, 430, 500, 560, 600,
820 and 1280 px: **no table scrolls and no page scrolls sideways**. The app
page is clean from 280 to 600 px and holds at 1.6x text on a 360px screen.
