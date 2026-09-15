"""Stage 3's gate: the W2 report renders, and what it prints is what was computed.

Run with: pytest -m network
"""

from __future__ import annotations

import re
from datetime import date, datetime, timezone

import pytest

from browns_report.config import Settings
from browns_report.ingest.preview import build_bundle
from browns_report.metrics import matchups, team_report
from browns_report.report import format as fmt
from browns_report.report.render_html import render

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    root = tmp_path_factory.mktemp("render")
    settings = Settings(gcp_project="", bq_dataset="test", bq_location="US",
                        bq_max_bytes_billed=1, raw_archive_dir=root / "raw",
                        output_dir=root / "out", data_dir=root)
    bundle = build_bundle(settings, on=date(2026, 9, 14),
                          as_of=datetime(2026, 9, 14, 12, tzinfo=timezone.utc), live=False)
    data = team_report.build(bundle)
    path = render(bundle, data, output_dir=settings.output_dir)
    return bundle, data, path.read_text(encoding="utf-8"), path


def test_file_and_tabs(rendered):
    bundle, _, html, path = rendered
    assert path.name == "2026-09-20_CLE-at-TB.html"
    assert "Cleveland Browns at Tampa Bay Buccaneers" in html
    for label in ("Matchup", "Team Profiles", "CLE Offense vs TB Defense",
                  "TB Offense vs CLE Defense", "Special Teams", "Sources &amp; audit"):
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


def test_every_source_is_listed(rendered):
    bundle, _, html, _ = rendered
    count = len(bundle.provenance())
    assert count > 10
    assert f"Show all {count} sources" in html
    assert html.count("<tr><td class=\"l\">") >= count


def test_table_headers_are_scoped_without_corrupting_thead(rendered):
    _, _, html, _ = rendered
    assert "<thead>" in html and 'scope="col"ead' not in html
