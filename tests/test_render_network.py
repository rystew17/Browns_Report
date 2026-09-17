"""Stage 3's gate: the W2 report renders, and what it prints is what was computed.

Run with: pytest -m network
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone

import pytest

from browns_report.config import Settings, load_settings
from browns_report.ingest.corpus import Corpus
from browns_report.ingest.preview import build_bundle
from browns_report.metrics import matchups, team_report
from browns_report.projections.attach import attach
from browns_report.report import format as fmt
from browns_report.report import view
from browns_report.report.render_html import render

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    """An isolated data directory, shared by this module's tests so the corpus
    is downloaded once rather than per test."""
    root = tmp_path_factory.mktemp("render")
    return Settings(gcp_project="", bq_dataset="test", bq_location="US",
                    bq_max_bytes_billed=1, raw_archive_dir=root / "raw",
                    output_dir=root / "out", data_dir=root)


@pytest.fixture(scope="module")
def rendered(settings):
    # No explicit cutoff: the build takes "now" (clamped to kickoff) without
    # fetching anything live, so it sees the snapshots on disk. A fixed past
    # cutoff would sit before every snapshot ever captured and the report
    # would have no injuries to show.
    bundle = build_bundle(settings, on=date(2026, 9, 14), live=False)
    data = team_report.build(bundle)
    # The projection reads the long corpus (eighteen seasons of play-by-play)
    # from the real data directory rather than downloading it again here; the
    # derived passer cache is still built fresh in the isolated directory.
    data.projection_warnings = attach(
        settings, bundle, data, corpus=Corpus(load_settings().data_dir / "corpus"))
    # A props snapshot on disk, priced at each projected player's median, so
    # the props table is rendered: its first real render crashed on Cloud Run
    # ('stamp' is undefined) because no test had ever drawn it.
    from browns_report.odds import store

    captured = bundle.as_of - timedelta(hours=1)
    quotes = []
    for player in data.player_projections:
        for key, market in player.markets.items():
            line = round(market.median) + 0.5
            quotes += [{"game_id": bundle.game.game_id, "window": "midweek",
                        "captured_at": captured, "book": "draftkings", "market": key,
                        "player": player.player, "side": side, "line": line,
                        "american": -110.0, "book_updated": None}
                       for side in ("over", "under")]
    store.record_quotes(settings.data_dir, quotes)
    # Not live, so the betting step reads ledgers and spends nothing.
    from browns_report.betting.attach import attach as attach_betting

    data.betting_warnings = attach_betting(
        settings, bundle, data, corpus=Corpus(load_settings().data_dir / "corpus"))
    path = render(bundle, data, output_dir=settings.output_dir)
    return bundle, data, path.read_text(encoding="utf-8"), path


def test_file_and_tabs(rendered):
    bundle, _, html, path = rendered
    assert path.name == "2026-09-20_CLE-at-TB.html"
    assert "Cleveland Browns at Tampa Bay Buccaneers" in html
    for label in ("Matchup", "Team Profiles", "CLE Offense vs TB Defense",
                  "TB Offense vs CLE Defense", "Special Teams", "Projections",
                  "Sources &amp; audit"):
        assert label in html, label


def test_no_uncomputed_values_leak_as_text(rendered):
    _, _, html, _ = rendered
    visible = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.S)
    leaks = re.findall(r">\s*(nan|NaN|None|inf|-inf|Undefined)\s*<", visible)
    assert not leaks, leaks
    assert "nan%" not in visible and "None%" not in visible


def test_printed_figures_are_the_computed_ones(rendered):
    _, data, html, _ = rendered
    prior = data.windows["prior"]
    for team in ("CLE", "TB"):
        assert fmt.epa(prior.offense.loc[team, "epa_per_play"]) in html
        assert fmt.epa(prior.defense.loc[team, "epa_per_play"]) in html
        assert fmt.number(prior.drives_offense.loc[team, "points_per_drive"], 2) in html
    assert data.records["CLE"].label in html


def test_weighted_figures_lead(rendered):
    _, data, html, _ = rendered
    blended = data.windows["blend"]
    assert blended.prior_share["CLE"] == pytest.approx(0.30)   # one game played
    season, prior = data.windows["season"], data.windows["prior"]
    # Each season is shrunk by its own sample first, then the two are weighted.
    from browns_report.metrics import shrink

    shrunk_season = shrink.shrink_frame(season.offense, season.league["offense"])
    shrunk_prior = shrink.shrink_frame(prior.offense, prior.league["offense"])
    expected = (0.7 * shrunk_season.loc["CLE", "epa_per_play"]
                + 0.3 * shrunk_prior.loc["CLE", "epa_per_play"])
    assert blended.offense.loc["CLE", "epa_per_play"] == pytest.approx(expected)
    assert fmt.epa(blended.offense.loc["CLE", "epa_per_play"]) in html
    assert "70% 2026 · 30% 2025" in html


def test_team_stats_lead_and_advanced_follows(rendered):
    _, data, html, _ = rendered
    for page in ('id="pmatch"', 'id="pprof"', 'id="punit1"', 'id="punit2"', 'id="pst"'):
        body = html.split(page, 1)[1].split("</section>", 1)[0]
        first_stats = body.find("Team stats") if page != 'id="pst"' else body.find("Kicking and punting")
        advanced = body.find("Advanced: EPA and expected")
        assert 0 <= first_stats < advanced, page
    blended = data.windows["blend"]
    assert fmt.number(blended.offense.loc["CLE", "total_yards_per_game"]) in html
    assert fmt.number(blended.scoring.loc["TB", "points_per_game"]) in html
    assert fmt.signed_number(blended.offense.loc["CLE", "turnover_margin_per_game"]) in html


def test_a_thin_sample_is_moderated_but_a_real_weakness_still_shows(rendered):
    """CLE went 0-for-2 in the red zone in week 1 and were 25th in 2025.

    Unshrunk, two trips produced a 15.8% weighted rate and an expected 0.8%
    in this matchup -- nonsense. Shrunk, the rate has to stay clearly below
    league (the weakness is real and the report must show it) while the
    matchup expectation returns to a possible number.
    """
    _, data, _, _ = rendered
    blended = data.windows["blend"]
    league = blended.league["drives_offense"]["red_zone_td_rate"]
    rate = blended.drives_offense.loc["CLE", "red_zone_td_rate"]
    assert data.windows["season"].drives_offense.loc["CLE", "red_zone_td_rate"] == 0.0
    assert 0.25 < rate < league
    red_zone = next(m for m in matchups.matchups_for(data.windows, "CLE", "TB")
                    if m.spec.key == "red_zone")
    assert 0.1 < red_zone.expectation < league
    assert red_zone.edge in ("defense", "even")


def test_matchup_board_matches_the_computation(rendered):
    _, data, html, _ = rendered
    board = matchups.matchups_for(data.windows, "CLE", "TB")
    assert {m.window for m in board} == {"blend"}
    for m in board:
        assert m.spec.title in html
        if m.expectation is not None:
            assert fmt.value(m.expectation, m.spec.kind) in html


def test_depth_and_unit_health_page(rendered):
    bundle, data, html, _ = rendered
    assert "Depth &amp; Unit Health" in html
    assert "Unit availability" in html and "Injury report" in html
    # The depth chart reads like a depth chart: positions down, depth across.
    assert "Depth chart" in html
    for header in (">1st<", ">2nd<", ">3rd<", ">4th<"):
        assert header in html, header
    assert "Offense" in html and "Special teams" in html

    # Every unit with snaps has an availability figure, and a healthy unit is
    # whole rather than blank.
    health = {h.unit: h for h in data.unit_health["CLE"]}
    assert health["OL"].availability is not None
    assert 0.0 <= health["OL"].availability <= 1.0
    # The depth chart is listed by unit, and the Browns' quarterback is on it.
    depth_rows = data.depth["CLE"]
    assert not depth_rows.empty and set(depth_rows["unit"]) >= {"QB", "OL", "DL"}
    # Base rates came from real seasons and say what history says.
    from browns_report.metrics import injury_base_rates

    out = injury_base_rates.probability(bundle.base_rates, "Out")
    questionable = injury_base_rates.probability(bundle.base_rates, "Questionable")
    assert out.probability < 0.02 and out.sample > 500
    assert 0.5 < questionable.probability < 0.85


def test_a_live_build_captures_injuries_and_they_reach_unit_health(settings):
    """Capture, snapshot and read back, end to end.

    An offline rebuild in a fresh data directory has no snapshots, which is
    correct but says nothing about whether injuries ever arrive. This builds
    live, so `capture` writes the snapshots the bundle then reads.
    """
    from browns_report.metrics import team_report

    bundle = build_bundle(settings, on=date(2026, 9, 14), live=True)
    assert bundle.espn_injuries, "capture did not snapshot ESPN injuries"
    data = team_report.build(bundle)
    browns = data.injuries["CLE"]
    assert browns, "no injuries reached the read-out"
    assert any(row.unavailable for row in browns), "nobody out on a 60-note feed"

    # A player on injured reserve took no snaps this season, so his weight
    # comes from last season -- otherwise every unit reads 100% available.
    health = {h.unit: h for h in data.unit_health["CLE"]}
    assert any(h.availability is not None and h.availability < 1.0 for h in health.values()), \
        "every Browns unit is whole despite players on injured reserve"

    html = render(bundle, data, output_dir=settings.output_dir).read_text(encoding="utf-8")
    assert "Injury report" in html
    assert any(row.player in html for row in browns)


def test_player_appendix(rendered):
    bundle, data, html, _ = rendered
    assert "Player Appendix" in html

    cards = data.cards["CLE"]
    counts = {}
    for card in cards:
        counts[card.unit] = counts.get(card.unit, 0) + 1
    # About fifteen a side plus the specialists, and nobody ruled out.
    assert 12 <= sum(counts[u] for u in ("QB", "RB", "WR", "TE", "OL")) <= 16
    assert 12 <= sum(counts[u] for u in ("DL", "LB", "CB", "S")) <= 14
    assert counts.get("ST", 0) >= 1
    assert not [c for c in cards if c.status in ("Out", "Injured Reserve")]

    # The figures must reach the *page*, not merely the view: `row.values` in
    # Jinja resolves to dict.values, the method, and rendered every cell as a
    # dash while the view underneath was correct.
    tables = {t["key"]: t for t in view.player_tables(data, "CLE")}
    quarterbacks = tables["QB"]["rows"]
    assert quarterbacks and quarterbacks[0]["player"] in html
    printed = 0
    for key, _, kind, _ in tables["QB"]["columns"]:
        value = quarterbacks[0]["values"][key]
        if value is not None and not fmt.missing(value):
            assert fmt.value(value, kind) in html, key
            printed += 1
    assert printed >= 5, "the quarterback table printed almost nothing"

    appendix = html.split('id="pplayers"', 1)[1].split("</section>", 1)[0]
    dashes = appendix.count(">–<")
    assert dashes < appendix.count("<td") * 0.6, "most of the appendix is dashes"

    # Counting stats lead, and rates carry a rank against the position: a
    # figure with no context tells a reader nothing.
    for header in (">Cmp<", ">Att<", ">Yds<", ">TD<", ">INT<", ">Tkl<", ">Sacks<"):
        assert header in appendix, header
    assert "Rates, with rank at the position" in appendix
    # The rank rides inline beside the figure. It used to sit under it as
    # "18th of 37", which stacked every cell two lines deep and read badly.
    assert re.search(r'<span class="rk">\d+(st|nd|rd|th)</span>', appendix), \
        "no position ranks printed"
    assert not re.search(r"\d+(st|nd|rd|th) of \d+", appendix), "rank subtext is back"
    # A rank without color is a number the reader has to decode.
    assert re.search(r'class="[^"]*t-(elite|good|poor|worst)', appendix), \
        "no tier coloring in the appendix"
    ranked = [c for c in quarterbacks[0]["cells"].values() if c["rank"]]
    assert ranked, "the quarterback's rates carry no rank"

    # Sourced layers that cover only part of the league are absent, never zero.
    visible = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.S)
    assert not re.findall(r">\s*(nan|NaN|None)\s*<", visible)


def test_every_source_is_listed(rendered):
    bundle, data, html, _ = rendered
    # The bundle's own fetches plus the corpus files the projection read, each
    # file once however many of the two used it.
    count = len(view.provenance_rows(bundle, data.projection_provenance))
    assert count > len(bundle.provenance()) > 10
    assert f"Show all {count} sources" in html
    assert html.count("<tr><td class=\"l\">") >= count


def test_table_headers_are_scoped_without_corrupting_thead(rendered):
    _, _, html, _ = rendered
    assert "<thead>" in html and 'scope="col"ead' not in html


def _note_sentences(html: str) -> list[str]:
    """Every written sentence on the page, tags and entities stripped."""
    import html as html_mod

    # Analysis cards: every plain <p> is a sentence group; the label paragraph
    # carries a class and is not prose.
    items = []
    for card in re.findall(r'<div class="read"[^>]*>(.*?)</div>', html, re.S):
        items += re.findall(r"<p>(.*?)</p>", card, re.S)
    return [html_mod.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", item)).strip())
            for item in items]


def test_the_written_notes_read_as_english(rendered):
    """A prose lint over the page itself.

    Every rule here is a bug that reached a built report: a stranded template
    field, a doubled article, a sentence with no full stop, a mid-sentence
    capital, and a finished season described in the present tense. Reading the
    output by eye found them; this is what stops them coming back.
    """
    _, _, html, _ = rendered
    sentences = _note_sentences(html)
    assert len(sentences) > 20, f"only {len(sentences)} written sentences on the page"

    for sentence in sentences:
        assert "{" not in sentence and "}" not in sentence, sentence
        assert "—" not in sentence, sentence
        assert not re.search(r"[+−-]0\.\d{3}", sentence), sentence
        assert "  " not in sentence, sentence
        assert sentence[0].isupper(), sentence
        assert sentence.rstrip().endswith((".", "?")), sentence
        lowered = sentence.lower()
        for doubled in (" the the ", " a a ", " is is ", " of of ", " in in ",
                        " for for ", " at at ", " an an ", " to to "):
            assert doubled not in lowered, (doubled, sentence)
        # A span that is over takes the past tense.
        if re.search(r"over 20\d\d", lowered):
            assert " is " not in lowered and " are " not in lowered, sentence


def test_no_written_sentence_is_printed_twice(rendered):
    """Sixty-odd sentences drawn from one vocabulary; two identical ones mean
    the ledger stopped spreading its choices."""
    _, _, html, _ = rendered
    sentences = _note_sentences(html)
    repeated = {s for s in sentences if sentences.count(s) > 1}
    assert not repeated, repeated


def test_rendering_twice_writes_the_same_words(rendered, settings):
    """The voice keeps state -- a ledger of what the page has already said --
    so that variety spreads across a document. That state must not leak into
    the output: the same bundle has to produce the same words every time, or
    the report stops being reproducible.
    """
    bundle, data, first, _ = rendered
    again = render(bundle, data, output_dir=settings.output_dir).read_text(encoding="utf-8")
    assert _note_sentences(again) == _note_sentences(first)


def test_projections_page(rendered):
    """Stage 7's gate on the page: the projection printed is the one computed,
    the market is compared and never called the close, and the held-out record
    sits beside the number."""
    _, data, html, _ = rendered
    assert data.projection_warnings == []
    p, d = data.projection, data.projection_detail
    page = re.search(r'<section class="page" id="pproj".*?</section>', html, re.S).group(0)

    assert f"{p.favorite} by {p.spread:.1f}" in page
    assert fmt.pct(p.win_probability) in page
    assert f"{d.backtest.games:,}" in page
    assert "Market line" in page and "Market close" not in page
    # Only held-out figures: every season scored was projected by a model
    # fitted on the seasons before it.
    assert all(s.season >= 2012 for s in d.backtest.seasons)
    for row in d.disagreement_table:
        assert f"{row.games:,}" in page

    note = " ".join(_note_sentences(page))
    assert "worse than" in note or "level with" in note or "better than" in note
    assert "52.4%" in note
    assert not re.search(r"the close|closed", note)
    # Every driver sentence divides the margin, so it follows the headline.
    from browns_report.insight.story import city

    assert note.index(city(p.favorite)) < note.index("points of")

    # The data behind it is listed with the rest of the sources.
    assert any("pbp" in str(row) for row in data.projection_provenance)


def test_player_projections_page(rendered):
    """The player figures printed are the ones projected, for the card players
    not ruled out, beside a held-out record that only uses earlier seasons."""
    _, data, html, _ = rendered
    assert data.projection_warnings == []
    page = re.search(r'<section class="page" id="pproj".*?</section>', html, re.S).group(0)
    projected = data.player_projections
    assert projected, "no player projections"
    ruled_out = {card.gsis_id for cards in data.cards.values() for card in cards
                 if card.status in ("Out", "Injured Reserve")}
    assert not ruled_out & {p.gsis_id for p in projected}
    for player in projected:
        assert player.player in page
        for market in player.markets.values():
            assert market.low <= market.median <= market.high
            assert f"{round(market.median) + 0:.0f}".replace("-", "−") in page
    backtest = data.player_backtest
    assert backtest is not None and backtest.last_season == data.projection.backtest.seasons[1]
    for score in backtest.markets:
        # The model has to beat a player's own recent average to be printed as
        # a gain, and the page says by how much.
        assert score.error < score.baseline_error
        assert fmt.pct(score.improvement) in page
    note = " ".join(_note_sentences(page))
    assert "recent average" in note and "mostly noise" in note


def test_betting_page_refuses_what_it_has_not_measured(rendered):
    """Every game line is judged against its held-out record and none is a
    bet; the page names the disclaimer and the credit budget."""
    bundle, data, html, _ = rendered
    assert not bundle.live and data.betting_warnings == []
    page = re.search(r'<section class="page" id="pbet".*?</section>', html, re.S).group(0)
    assert "Not Gambling Advice" in page and "Odds API credits" in page
    view = data.betting
    assert view.game_rows, "no game-line prices on the page"
    assert all(row["verdict"].label in ("No", "Not yet", "Not measured") for row in view.game_rows)
    assert all(row["verdict"].reason in page.replace("&#39;", "'") for row in view.game_rows)
    assert view.summary.startswith("Nothing to bet")
    # A rebuild never pulls: the credits panel reports only what live builds did.
    assert view.credits["cap"] == 120 and view.credits["reserve"] == 100


def test_the_analysis_reads_as_cards_not_as_loose_bullets(rendered):
    """Scattered bullets between tables were passed over as method notes."""
    _, _, html, _ = rendered
    assert '<ul class="notes">' not in html
    cards = re.findall(r'<div class="read"[^>]*>(.*?)</div>', html, re.S)
    assert len(cards) >= 6
    for card in cards:
        assert '<p class="read-label">' in card and re.search(r"<p>.+?</p>", card, re.S)


def test_betting_page_renders_a_props_snapshot(rendered):
    _, data, html, _ = rendered
    page = re.search(r'<section class="page" id="pbet".*?</section>', html, re.S).group(0)
    assert data.betting.prop_rows, "the seeded snapshot produced no priced props"
    assert "midweek snapshot, taken" in page
    for row in data.betting.prop_rows:
        assert row["player"] in page
    assert all(row["verdict"].label == "Not measured" for row in data.betting.prop_rows)
