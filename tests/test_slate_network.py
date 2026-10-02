"""The slate report, built and rendered against the real corpus.

Run with: pytest -m network

The assertions are against the *rendered page*, not the layer beneath it.
Twice in this repo a test passed on data that never reached the HTML, so what
a page prints is what is checked here: the projection, the posted lines, the
players and the audit.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np
import pytest

from browns_report.config import Settings, load_settings
from browns_report.ingest.corpus import Corpus
from browns_report.projections import engine
from browns_report.slate import build as slate_build
from browns_report.slate import render as slate_render

pytestmark = pytest.mark.network

# A Thursday in week 4 of 2026: one game played, the rest of the week ahead.
AS_OF = datetime(2026, 10, 2, 12, tzinfo=timezone.utc)
GAMES = ["2026_04_IND_WAS", "2026_04_NE_BUF"]


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    """The real corpus, with output written somewhere disposable."""
    live = load_settings()
    root = tmp_path_factory.mktemp("slate")
    return Settings(gcp_project="", bq_dataset="test", bq_location="US",
                    bq_max_bytes_billed=1, raw_archive_dir=root / "raw",
                    output_dir=root / "out", data_dir=live.data_dir)


def body_of(html: str) -> str:
    """The page without its stylesheet.

    The shared CSS carries the game preview's own ids and comments (#pbet, a
    note about a verdict's reason), so a word search over the whole file finds
    words the page never shows a reader.
    """
    return html.split("</style>", 1)[-1]


@pytest.fixture(scope="module")
def built(settings):
    corpus = Corpus(settings.data_dir / "corpus")
    out = slate_build.build(settings, as_of=AS_OF, live=False, corpus=corpus, only=GAMES)
    paths = slate_render.render_all(out, output_dir=settings.output_dir)
    pages = {path.name: path.read_text(encoding="utf-8") for path in paths}
    return out, pages


def test_the_week_is_selected_and_a_played_game_is_not_projected(built):
    out, _ = built
    assert (out.season, out.week) == (2026, 4)
    assert "2026_04_PIT_CLE" in out.skipped, "Thursday's game was projected anyway"
    assert {page.game.game_id for page in out.games} == set(GAMES)


def test_every_page_prints_its_projection_and_its_lines(built):
    out, pages = built
    for page in out.games:
        html = pages[slate_render.page_name(page.game)]
        projection = page.data.projection
        # The projected margin, as the page spells it.
        assert f"{projection.favorite} by {abs(projection.margin):.1f}" in html
        assert "The posted lines" in html
        assert "Not gambling advice" in html
        # Spread, moneyline and total each have a row.
        for label in ("Spread", "Moneyline", "Total"):
            assert f">{label}" in html, label
        # No verdict language anywhere: this report states lines, never advises.
        body = body_of(html).lower()
        # The preview's betting page language, which this report does not use.
        # ("no bet is suggested" is this page's own disclaimer, and stays.)
        for banned in ("verdict", "clears its record", "we like", "best bet",
                       "priced in", "inside our own error"):
            assert banned not in body, banned


def test_a_pages_numbers_are_the_ones_the_shared_fit_produced(built):
    """The condensing must not change a figure. Every page's margin, total and
    win probability is the one projecting that game on its own gives."""
    out, pages = built
    projected = out.games[0]
    corpus = Corpus(load_settings().data_dir / "corpus")
    from browns_report.projections import drives as drives_mod
    from browns_report.projections import history

    cache = load_settings().data_dir / "derived"
    past = history.load(corpus, as_of=out.as_of, cache_dir=cache, last_season=out.season)
    drive_rows = drives_mod.cached_drives(corpus, list(range(2021, 2026)), cache)
    alone = engine.project(past.games, past.passers, projected.game.game_id,
                           drive_rows=drive_rows)

    shared = projected.data.projection
    assert shared.margin == pytest.approx(alone.game.margin, abs=1e-9)
    assert shared.total == pytest.approx(alone.game.total, abs=1e-9)
    assert shared.win_probability == pytest.approx(alone.game.win_probability, abs=1e-9)


def test_the_player_medians_reach_the_page(built):
    out, pages = built
    for page in out.games:
        html = pages[slate_render.page_name(page.game)]
        assert page.data.player_projections, "no player projections were built"
        for projection in page.data.player_projections[:5]:
            assert projection.player in html, projection.player
        # Both clubs' players, not one.
        clubs = {p.team for p in page.data.player_projections}
        assert clubs == {page.game.away, page.game.home}


def test_the_index_links_every_page_it_lists(built):
    out, pages = built
    index = pages["index.html"]
    for page in out.games:
        assert f'href="{slate_render.page_name(page.game)}"' in index
    # A game with no page is listed with its result and is not a link.
    assert "PIT at CLE" in index
    assert 'href=""' not in index


def test_a_page_says_where_every_number_came_from(built):
    out, pages = built
    for page in out.games:
        html = pages[slate_render.page_name(page.game)]
        assert "Sources and audit" in html
        body = body_of(html)
        # Printed to sixteen characters, as the preview prints them.
        digests = re.findall(r"<td class=\"l\">([0-9a-f]{16})…</td>", body)
        assert len(digests) > 5, "the audit table carries no sha256 digests"
        assert "nflverse" in body, "the corpus files the page read are not listed"


def test_the_house_rules_hold_on_every_page(built):
    """No em dash, no stray NaN, light theme pinned, and nine sections that
    fold. Each of these has been a real defect in this repo."""
    out, pages = built
    for name, html in pages.items():
        body = body_of(html)
        assert "—" not in body, f"em dash in {name}"
        # A bare NaN in a cell, not the "nan" inside a name like Keenan Allen.
        assert not re.search(r">\s*nan\s*<", body, re.I), f"NaN reached {name}"
        assert ">None<" not in body, f"None reached {name}"
        assert "color-scheme: light" in html
    for page in out.games:
        html = pages[slate_render.page_name(page.game)]
        sections = re.findall(r'<details class="sec" id="([a-z-]+)"', html)
        assert sections == ["s-game", "s-proj", "s-market", "s-units", "s-stats",
                            "s-health", "s-players", "s-record", "s-sources"]
        # The three a reader wants first are open; the rest fold away.
        assert html.count('<details class="sec" id="s-game" open>') == 1
        assert '<details class="sec" id="s-units">' in html


def test_a_page_never_prints_the_same_sentence_twice(built):
    """The house rule, and a trap this page fell into: the projection note
    already ends on the held-out record, so a second card repeating it put the
    same two sentences on one page."""
    _out, pages = built
    for name, html in pages.items():
        cards = re.findall(r'<div class="read"[^>]*>(.*?)</div>', html, re.S)
        said = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", block)).strip()
                for card in cards
                for block in re.findall(r"<p>(.*?)</p>", card, re.S)]
        # The card's own label is a <p> too, and several cards share one.
        said = [s for s in said if s and not s.isupper()]
        repeated = sorted({s for s in said if said.count(s) > 1})
        assert not repeated, f"{name} prints these twice: {repeated}"


def test_two_builds_of_the_same_week_are_the_same_report(settings):
    """Reproducibility, the repo's acid test: same cutoff, same pages, apart
    from the run id and the build stamp."""
    corpus = Corpus(settings.data_dir / "corpus")
    pages = []
    for _ in range(2):
        out = slate_build.build(settings, as_of=AS_OF, live=False, corpus=corpus,
                                only=GAMES[:1])
        paths = slate_render.render_all(out, output_dir=settings.output_dir)
        page = next(p for p in paths if p.name != "index.html")
        text = page.read_text(encoding="utf-8")
        text = text.replace(out.run_id, "RUN")
        pages.append(re.sub(r"\d{4}-\d\d-\d\d \d?\d:\d\d:\d\d [AP]M", "STAMP", text))
    assert pages[0] == pages[1]


def test_the_market_block_reads_the_right_side_of_each_line(built):
    """A favorite's cover probability is the favorite's, not the home team's.
    Reading the home side for an away favorite would print a number that is
    confidently backwards."""
    from browns_report.slate import view as slate_view

    out, _ = built
    for page in out.games:
        row = slate_view.game_row(page.data.game_history, page.game.game_id)
        lines = {line.label: line for line in
                 slate_view.market_lines(row, page.data.projection_detail)}
        spread = lines.get("Spread")
        if spread is None or spread.our_probability is None:
            continue
        home_cover = page.data.projection_detail.cover_probability
        line_value = float(row["spread_line"])
        expected = home_cover if line_value >= 0 else 1 - home_cover
        assert spread.our_probability == pytest.approx(expected)
        assert np.isfinite(spread.our_probability)
