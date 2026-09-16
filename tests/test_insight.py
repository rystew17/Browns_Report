"""The written notes: what gets said, how it is worded, and that it is said
the same way twice.

No sentence is generated. These tests pin the properties that make the claim
checkable -- the same game produces the same words, a figure in a sentence is a
figure on the page -- and the property that makes it readable: every template
has to be grammatical with every phrasing it can be paired with.
"""

from __future__ import annotations

import re
import subprocess
import sys

import pytest

from browns_report.insight import findings, notes, voice
from browns_report.metrics import matchups as mu
from browns_report.report import view


@pytest.fixture
def ledger():
    return voice.Ledger()


# ---------------------------------------------------------------------------
# Voice
# ---------------------------------------------------------------------------


def test_every_band_offers_a_phrasing():
    for scale in voice.SCALES.values():
        for _, name, phrasings in scale.bands:
            assert phrasings, f"{scale.key}/{name}"


def test_no_phrasing_is_reused_between_bands_of_one_scale():
    """Two bands are different claims. A phrasing in both makes the claim
    unreadable: the reader cannot tell which one was meant."""
    for scale in voice.SCALES.values():
        seen: dict[str, str] = {}
        for _, name, phrasings in scale.bands:
            for phrasing in phrasings:
                assert phrasing not in seen, f"{scale.key}: {phrasing!r} in {seen.get(phrasing)} and {name}"
                seen[phrasing] = name


def test_a_subject_is_worded_the_same_way_every_time():
    first = voice.Ledger().describe(voice.TEAM_RANK, 2, subject="CLE", aspect="epa")
    assert first
    for _ in range(25):
        assert voice.Ledger().describe(
            voice.TEAM_RANK, 2, subject="CLE", aspect="epa") == first


def test_the_wording_survives_a_new_process():
    """Python salts `str.__hash__` per process, so a hash-based picker words the
    same report differently on every run. The picker uses zlib.crc32."""
    code = ("from browns_report.insight import voice;"
            "print(voice.Ledger().describe(voice.TEAM_RANK, 2, subject='CLE', aspect='epa'))")
    seen = {subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, check=True).stdout.strip()
            for _ in range(2)}
    assert len(seen) == 1, seen


def test_the_page_exhausts_its_vocabulary_before_repeating(ledger):
    """Nine findings in one band must read nine different ways."""
    band = dict((name, phrasings) for _, name, phrasings in voice.TEAM_RANK.bands)["elite"]
    said = [ledger.describe(voice.TEAM_RANK, 2, subject=f"club{i}", aspect="epa")
            for i in range(len(band))]
    assert len(set(said)) == len(band)


def test_variety_never_changes_the_claim(ledger):
    """Every phrasing the ledger hands back for one value is from one band."""
    band_name = ledger.band_of(voice.TEAM_RANK, 2)
    options = dict((name, set(p)) for _, name, p in voice.TEAM_RANK.bands)[band_name]
    for i in range(12):
        assert ledger.describe(voice.TEAM_RANK, 2, subject=f"c{i}", aspect="a") in options


def test_bands_follow_the_value():
    assert voice.TEAM_RANK.band(1)[0] == "elite"
    assert voice.TEAM_RANK.band(16)[0] == "middling"
    assert voice.TEAM_RANK.band(32)[0] == "worst"
    assert voice.TEAM_RANK.band(None) is None
    # An "at_least" scale reads the other way up.
    assert voice.PLAYER.band(95)[0] == "elite"
    assert voice.PLAYER.band(5)[0] == "worst"


def test_a_team_is_never_described_in_unit_vocabulary():
    """"CLE is one of the better units in points per game" is not English about
    a club, so the two ladders are kept apart."""
    team_words = {p for _, _, ps in voice.TEAM_RANK.bands for p in ps}
    assert not any("unit" in phrase for phrase in team_words)


# ---------------------------------------------------------------------------
# Every template against every phrasing
# ---------------------------------------------------------------------------

# One set of fields per bank, covering every field its templates use.
BANK_FIELDS = {
    "team": dict(subject="CLE", label="points per game", figure="18.3", rank="32nd"),
    "team_verdict": dict(subject="CLE", label="points per game", figure="18.3",
                         rank="32nd"),
    "trend": dict(club="CLE", possessive="CLE's", side="offense",
                  side_cap="Offense", verb="is", recent="+0.05",
                  baseline="−0.02", when="this season",
                  when_cap="This season"),
    "unit_matchup": dict(
        metric="Passing game", offense="CLE", offense_rank="31st", defense="TB",
        defense_rank="12th", projection="−0.138", league="+0.068", holder="TB",
        side="defense", worth="7.5 pts/game", preposition="in the passing game",
        preposition_cap="In the passing game"),
    "player": dict(player="Jerry Jeudy", possessive="Jerry Jeudy's",
                   label="EPA per target", figure="−1.522", percentile="3rd"),
    "player_share": dict(player="Jerry Jeudy", possessive="Jerry Jeudy's",
                         label="EPA per target", figure="−1.522",
                         percentile="3rd", share="84%"),
    "health": dict(club="CLE", possessive="CLE's", unit="cornerbacks",
                   unit_cap="Cornerbacks", preposition="at cornerback", verb="are",
                   pronoun="their", availability="89.6%", names="Denzel Ward"),
    "special_teams_margin": dict(club="CLE", possessive="CLE's", phase="special teams",
                                 phase_cap="Special teams", verb="are", figure="+2.22",
                                 rank="5th"),
    "special_teams_phase": dict(club="CLE", possessive="CLE's", phase="kick returns",
                                phase_cap="Kick returns", verb="are", figure="+3.13",
                                rank="1st", when="over 2025", when_cap="Over 2025"),
    "special_teams_rate": dict(club="CLE", possessive="CLE's", phase="punt placement",
                               phase_cap="Punt placement", verb="is", figure="35.8%",
                               rank="27th"),
    "projection": dict(favorite="TB", underdog="CLE", margin="8.2",
                       confidence="74%"),
    "market": dict(market="TB by 8.5", model="TB by 8.2"),
    "market_sides": dict(),
    "passer": dict(player="Baker Mayfield", possessive="Baker Mayfield's", median="216",
                   low="114", high="310"),
    "scorer": dict(player="Bucky Irving", club="TB", club_possessive="TB's", chance="44%",
                   stat="rushing yards", stat_compound="rushing-yards", median="57",
                   low="18", high="113"),
    "driver": dict(label="pass protection", points="3.1 points", team="CLE",
                   possessive="CLE's"),
    "disagreement": dict(band="4.5 to 6 points", rate="49.1%", games="169 games",
                         verdict="a coin flip, short of the 52.4% standard betting prices need"),
    "depth_listed": dict(club="CLE", possessive="CLE's", player="Jerry Jeudy",
                         slot="receivers", slot_cap="Receivers",
                         preposition="at receiver", share="12.0%"),
    "depth_unlisted": dict(club="CLE", possessive="CLE's", player="Harold Fannin",
                           slot="tight ends", slot_cap="Tight ends",
                           preposition="at tight end", share="61.3%"),
}

# Which scale's phrasings each bank has to read well with.
BANK_SCALE = {
    "team": voice.TEAM_RANK,
    "team_verdict": voice.TEAM_VERDICT,
    "trend": voice.TREND,
    "unit_matchup": voice.EDGE,
    "player": voice.PLAYER,
    "player_share": voice.PLAYER,
    "health": voice.AVAILABILITY,
    "special_teams_margin": voice.SPECIAL_TEAMS,
    "special_teams_rate": voice.UNIT_RANK,
    "special_teams_phase": voice.UNIT_RANK,
    "projection": voice.CONFIDENCE,
    "market": voice.MARKET_GAP,
}


def test_every_bank_has_fields_for_its_templates():
    assert set(BANK_FIELDS) == set(voice.TEMPLATES)


@pytest.mark.parametrize("bank", sorted(voice.TEMPLATES))
def test_every_template_renders_with_every_phrasing_it_can_be_given(bank):
    """The picker treats templates and phrasings as interchangeable, so each
    combination has to stand on its own. This is the test that catches a
    template wanting a field nobody supplies, and a phrase that reads as
    nonsense in a particular frame.
    """
    from browns_report.insight import grammar as g

    scale = BANK_SCALE.get(bank)
    phrasings = ([p for _, _, ps in scale.bands for p in ps] if scale else [""])
    for template in voice.TEMPLATES[bank]:
        for phrase in phrasings:
            fields = dict(BANK_FIELDS[bank])
            if "{phrase}" in template:
                fields["phrase"] = phrase
            if "{phrase_cap}" in template:
                fields["phrase_cap"] = phrase[:1].upper() + phrase[1:]
            rendered = g.sentence(template.format(**fields))
            assert "{" not in rendered and "}" not in rendered
            assert "  " not in rendered, rendered
            assert rendered.endswith("."), rendered
            # A sentence opening on a numeral reads as a table cell.
            assert rendered[0].isupper(), rendered
            # A frame that names the league collides with the many phrasings
            # that already do: "well short of the league at 16.9, 29th in the
            # league".
            for word in ("league", "position", "average"):
                assert rendered.lower().count(word) <= 1, (word, rendered)
            # A phrasing dropped into the wrong frame shows up as a doubled
            # article or a stranded preposition.
            for slip in (" a a ", " the the ", " is is ", " in in ", " of of ",
                         " for for ", " at at ", " a an ", " an a "):
                assert slip not in rendered.lower(), (slip, rendered)


def test_no_template_pairs_a_plural_phrase_with_a_singular_frame():
    """"TB is a genuine edge" reached the page: the phrasings describe a
    kicking game, so the phase has to be the subject, never the club."""
    for template in voice.TEMPLATES["special_teams_margin"]:
        head = template.split("{phrase}")[0]
        assert "{phase}" in head or "{phase_cap}" in head, template


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


def _row(metric: str, label: str, team: str, value: float, rank: int,
         teams: int = 32, source: str = "offense"):
    row = view.Row(label=label, glossary=metric, kind="epa", source=source,
                   metric=metric, direction=True)
    row.cells[("blend", team)] = view.Cell(value, rank, teams)
    return row


def test_only_figures_near_an_end_of_the_league_become_findings():
    rows = [_row("a", "Metric A", "CLE", 0.2, 1),
            _row("b", "Metric B", "CLE", 0.0, 16),
            _row("c", "Metric C", "CLE", -0.3, 31)]
    assert {f.aspect for f in findings.team_findings(rows, "CLE")} == {"a", "c"}


def test_a_subject_is_held_to_its_budget_and_keeps_the_most_remarkable():
    rows = [_row("a", "A", "CLE", 0.1, 5), _row("b", "B", "CLE", 0.1, 3),
            _row("c", "C", "CLE", 0.1, 32), _row("d", "D", "CLE", 0.1, 30)]
    found = findings.team_findings(rows, "CLE")
    assert len(found) == findings.BUDGET["team"]
    assert [f.aspect for f in found] == ["c", "b", "d"]


def test_leading_the_league_and_trailing_it_are_equally_worth_saying():
    best = findings.team_findings([_row("a", "A", "CLE", 0.1, 1)], "CLE")[0]
    worst = findings.team_findings([_row("a", "A", "CLE", 0.1, 32)], "CLE")[0]
    assert best.distance == pytest.approx(worst.distance)
    assert best.flattering and not worst.flattering


def test_findings_are_ordered_independently_of_input_order():
    rows = [_row("a", "A", "CLE", 0.1, 1), _row("b", "B", "CLE", 0.1, 32)]
    assert ([f.aspect for f in findings.team_findings(rows, "CLE")]
            == [f.aspect for f in findings.team_findings(rows[::-1], "CLE")])


def test_a_figure_with_no_rank_is_never_a_finding():
    row = view.Row(label="A", glossary="a", kind="epa", source="offense",
                   metric="a", direction=True)
    row.cells[("blend", "CLE")] = view.Cell(0.5, None, 32)
    assert findings.team_findings([row], "CLE") == []


def test_a_section_note_draws_from_both_clubs():
    rows = [_row("a", "A", "CLE", 0.1, 32), _row("a", "A", "TB", 0.1, 1)]
    rows[0].cells[("blend", "TB")] = view.Cell(0.1, 1, 32)
    found = findings.section_findings(rows, ("CLE", "TB"))
    assert {f.club for f in found} == {"CLE", "TB"}


def _matchup(key: str, worth: float, edge: str = "offense"):
    spec = mu.MatchupSpec(key, key.replace("_", " ").title(), "team",
                          f"{key}_metric", f"{key} label", "epa", 0.05)
    return mu.Matchup(spec=spec, window="blend",
                      offense=mu.Side("CLE", 0.1, 4, 1),
                      defense=mu.Side("TB", 0.0, 28, 1),
                      league=0.0, teams=32, expectation=0.1, delta=0.1,
                      edge=edge, worth=worth)


def test_only_matchups_with_a_called_edge_are_findings():
    found = findings.unit_findings([_matchup("pass", 4.0),
                                    _matchup("run", 0.1, edge="even")])
    assert [f.aspect for f in found] == ["pass"]


def test_the_widest_matchup_leads():
    found = findings.unit_findings([_matchup("run", 1.5), _matchup("pass", 6.0)])
    assert [f.aspect for f in found] == ["pass", "run"]


# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------


def test_a_team_sentence_carries_the_figure_and_the_rank_it_describes(ledger):
    found = findings.team_findings([_row("a", "EPA per play", "CLE", -0.25, 31)], "CLE")
    sentence = notes.team_sentence(found[0], ledger)
    assert "CLE" in sentence and "31st" in sentence and "−0.250" in sentence
    assert sentence.endswith(".")


def test_a_unit_sentence_names_both_sides_and_what_the_gap_is_worth(ledger):
    found = findings.unit_findings([_matchup("pass", 4.0)])
    sentence = notes.unit_sentence(found[0], ledger)
    assert "CLE" in sentence and "TB" in sentence
    assert "4th" in sentence and "28th" in sentence and "pts/game" in sentence


def test_what_a_gap_is_worth_is_unsigned_once_the_holder_is_named(ledger):
    """`fmt.worth` signs toward the offense, so a defense's edge printed as
    "worth -7.5 pts/game" for the side that gained it."""
    from browns_report.report import format as fmt

    defensive = _matchup("pass", -7.5, edge="defense")
    assert fmt.worth_unsigned(defensive) == "7.5 pts/game"
    sentence = notes.unit_sentence(findings.unit_findings([defensive])[0], ledger)
    assert "worth 7.5 pts/game" in sentence and "−7.5" not in sentence


def test_an_acronym_label_is_not_lower_cased_mid_sentence():
    from browns_report.insight import grammar as g
    assert g.lower_first("EPA per target") == "EPA per target"
    assert g.lower_first("Yards per carry") == "yards per carry"


def test_the_same_findings_produce_the_same_sentences():
    built = []
    for _ in range(3):
        found = findings.unit_findings([_matchup("pass", 4.0), _matchup("run", 2.0)])
        built.append(tuple(notes.unit_notes(found, voice.Ledger())))
    assert len(set(built)) == 1


def test_two_notes_in_a_row_do_not_reuse_one_phrasing(ledger):
    found = findings.unit_findings([_matchup("pass", 4.0), _matchup("run", 3.5)])
    first, second = notes.unit_notes(found, ledger)
    assert first != second


def test_no_sentence_leaves_a_template_field_unfilled(ledger):
    """A stray brace means a field went missing, which `str.format` would have
    raised on -- this guards the rendered text itself."""
    found = findings.unit_findings([_matchup("third_down", 5.0)])
    for sentence in notes.unit_notes(found, ledger):
        assert "{" not in sentence and "}" not in sentence


# ---------------------------------------------------------------------------
# Projections -- the Stage 7 seam
# ---------------------------------------------------------------------------


def _projected(**kwargs):
    from browns_report.insight import projection as pj

    fields = dict(home="TB", away="CLE", margin=8.2, win_probability=0.74,
                  total=40.5, market_margin=8.5)
    fields.update(kwargs)
    return pj.ProjectedGame(**fields)


def test_a_margin_is_always_the_home_margin():
    """One sign convention, stated once. Converting at each call site is how a
    report ends up confidently backing the wrong team."""
    game = _projected()
    assert game.favorite == "TB" and game.underdog == "CLE"
    assert game.margin_for("TB") == pytest.approx(8.2)
    assert game.margin_for("CLE") == pytest.approx(-8.2)
    away_game = _projected(margin=-3.0)
    assert away_game.favorite == "CLE" and away_game.spread == pytest.approx(3.0)
    with pytest.raises(KeyError):
        game.margin_for("PIT")


def test_confidence_reads_the_same_whichever_side_is_liked():
    assert _projected(win_probability=0.74).confidence == pytest.approx(0.74)
    assert _projected(win_probability=0.26).confidence == pytest.approx(0.74)


def test_the_market_gap_says_whether_the_model_adds_anything():
    assert _projected(margin=8.2, market_margin=8.5).market_gap == pytest.approx(-0.3)
    assert _projected(market_margin=None).market_gap is None


def test_drivers_come_back_largest_first_and_ties_break_on_the_label():
    from browns_report.insight import projection as pj

    game = _projected(drivers=(pj.Driver("B", 1.0), pj.Driver("A", 1.0),
                               pj.Driver("Big", -4.0)))
    assert [d.label for d in game.leading_drivers] == ["Big", "A", "B"]


def test_a_projection_note_states_the_model_the_market_and_the_record(ledger):
    from browns_report.insight import projection as pj

    game = _projected(
        drivers=(pj.Driver("Cleveland pass protection", -3.1),),
        backtest=pj.Backtest(seasons=(2012, 2025), games=3700, margin_error=9.8,
                             market_margin_error=9.6))
    text = " ".join(notes.projection_note(game, ledger))
    assert "TB" in text and "8.2" in text
    assert "8.5" in text                      # the closing line
    assert "pass protection" in text          # why
    assert "9.8" in text and "9.6" in text     # the held-out record
    assert "worse than" in text               # stated precisely, not softened


def test_a_projection_with_no_record_says_so(ledger):
    """A number with no track record is the one a reader most needs warning
    about, so silence is not an option."""
    text = " ".join(notes.projection_note(_projected(), ledger))
    assert "no held-out record" in text


def test_no_projection_produces_no_note(ledger):
    assert notes.projection_note(None, ledger) == []


def test_a_contrast_pairs_a_strength_with_a_weakness():
    """Either half alone is a fact; the two together are a read on the team."""
    rows = [_row("good", "Fourth-down go rate", "CLE", 0.24, 5),
            _row("bad", "Red-zone touchdown rate", "CLE", 0.49, 32)]
    found = findings.team_findings(rows, "CLE", budget=50)
    pairs = findings.contrasts(found)
    assert len(pairs) == 1
    strength, weakness = pairs[0]
    assert strength.flattering and not weakness.flattering


def test_a_contrast_is_never_manufactured_from_middling_figures():
    """Both halves must clear the significance bar on their own."""
    rows = [_row("a", "A", "CLE", 0.1, 1), _row("b", "B", "CLE", 0.1, 3)]
    assert findings.contrasts(findings.team_findings(rows, "CLE", budget=50)) == []


def test_a_contrast_note_sets_the_two_against_each_other(ledger):
    rows = [_row("good", "Fourth-down go rate", "CLE", 0.24, 5),
            _row("bad", "Red-zone touchdown rate", "CLE", 0.49, 32)]
    pairs = findings.contrasts(findings.team_findings(rows, "CLE", budget=50))
    sentence = notes.contrast_note(pairs[0], ledger)
    assert "fourth-down go rate" in sentence and "red-zone touchdown rate" in sentence
    assert "5th" in sentence and "32nd" in sentence
    # The two halves are joined, not merely listed.
    assert any(word in sentence for word in
               ("Against that", "on the other hand", "Set against it",
                "In the other direction")), sentence


def test_a_club_is_never_called_a_weakness():
    """"CLE is a real weakness in first downs per game" reached the page. The
    club-subject frames take adjectives; the noun phrases that name a metric
    live in their own scale, with their own frames.
    """
    for _, _, phrasings in voice.TEAM_RANK.bands:
        for phrase in phrasings:
            assert not phrase.startswith(("a genuine", "a real", "a glaring",
                                          "a severe", "a modest", "a plus",
                                          "a problem", "an outright")), phrase
    for template in voice.TEAM_TEMPLATES:
        assert template.index("{subject}") < template.index("{phrase}"), template


def test_no_phrasing_names_the_subject_its_frame_supplies():
    """A frame appends "for CLE", so a phrasing carrying its own possessive
    produced "points per drive is this team's worst trait for CLE"."""
    for scale in voice.SCALES.values():
        for _, name, phrasings in scale.bands:
            for phrase in phrasings:
                assert "this team" not in phrase, f"{scale.key}/{name}: {phrase}"
                assert "the team" not in phrase, f"{scale.key}/{name}: {phrase}"


# ---------------------------------------------------------------------------
# Trends
# ---------------------------------------------------------------------------


def _series(values, rate="epa_per_play", rolling=3):
    import pandas as pd

    return pd.DataFrame({"game_id": [f"g{i}" for i in range(len(values))],
                         rate: values, f"{rate}_rolling{rolling}": values})


def test_a_trend_needs_two_windows_that_do_not_overlap():
    """Five games cannot show a direction of travel: the first three and the
    last three would share a game, so the comparison is partly with itself."""
    short = {"CLE": {"season:offense:epa_per_play": _series([0.0, 0.1, 0.2, 0.3, 0.4])}}
    assert findings.trend_findings(short, ["CLE"]) == []
    long = {"CLE": {"season:offense:epa_per_play":
                    _series([0.0, 0.0, -0.05, 0.1, 0.1, 0.15])}}
    assert len(findings.trend_findings(long, ["CLE"])) == 1


def test_a_defense_improves_by_allowing_less():
    """Positive always means improving, whichever side of the ball it is."""
    allowing_less = {"CLE": {"season:defense:epa_per_play":
                             _series([0.2, 0.2, 0.20, 0.0, 0.0, -0.05])}}
    found = findings.trend_findings(allowing_less, ["CLE"])
    assert len(found) == 1 and found[0].band_value > 0


def test_a_flat_unit_is_not_a_trend():
    flat = {"CLE": {"season:offense:epa_per_play":
                    _series([0.10, 0.10, 0.10, 0.11, 0.11, 0.11])}}
    assert findings.trend_findings(flat, ["CLE"]) == []


def test_a_trend_sentence_carries_both_windows(ledger):
    rising = {"CLE": {"season:offense:epa_per_play":
                      _series([0.0, 0.0, -0.05, 0.1, 0.1, 0.15])}}
    found = findings.trend_findings(rising, ["CLE"])
    sentence = notes.trend_sentence(found[0], ledger, season=2026)
    assert "CLE" in sentence and "+0.150" in sentence and "−0.050" in sentence
    assert "this season" in sentence


def test_a_finished_season_reads_in_the_past_tense(ledger):
    """"Over 2025, CLE's defense is edging forward" reached the page."""
    rising = {"CLE": {"prior:offense:epa_per_play":
                      _series([0.0, 0.0, -0.05, 0.1, 0.1, 0.15])}}
    found = findings.trend_findings(rising, ["CLE"], label="prior")
    sentence = notes.trend_sentence(found[0], ledger, season=2026)
    assert "over 2025" in sentence.lower()
    assert " is " not in sentence, sentence


def test_no_trend_phrasing_anchors_itself_in_time():
    """These describe a span that may be running or finished, so "lately" is
    wrong half the time."""
    for _, name, phrasings in voice.TREND.bands:
        for phrase in phrasings:
            assert "lately" not in phrase, f"{name}: {phrase}"


def test_a_raw_phase_total_always_names_the_span_it_rests_on():
    """Phase totals are never weighted and never shrunk, so "1st in kick
    returns" off a single game is the noise the rest of the module refuses.
    Every phase frame carries the season it covers."""
    for template in voice.TEMPLATES["special_teams_phase"]:
        assert "{when}" in template or "{when_cap}" in template, template
        # And it is a season total, so no frame may call it a per-game figure.
        assert "a game" not in template, template
    assert findings.MIN_PHASE_GAMES >= 4


def test_a_finished_kicking_season_reads_in_the_past_tense(ledger):
    """"Over 2025, JAX's kick coverage is 6th" reached the page."""
    finding = findings.Finding(
        subject="JAX", kind="special_teams", aspect="kick_coverage_epa_oa",
        label="Kick coverage", value=6.99, kind_of_value="epa2",
        scale="unit_rank", rank=6, teams=32, club="JAX",
        detail={"window": "prior"})
    sentence = notes.special_teams_sentence(finding, ledger, season=2026)
    assert "over 2025" in sentence.lower()
    assert " is " not in sentence and " are " not in sentence, sentence


class _Game:
    season = 2026


def test_before_kickoff_the_sample_note_says_so():
    """"CLE zero games and JAX zero games into 2026" buries the point."""
    text = notes.sample_sentence(game=_Game(), played={"CLE": 0, "JAX": 0},
                                 teams=("CLE", "JAX"))
    assert "neither club has played" in text and "zero games" not in text


def test_a_designation_reads_as_english_after_a_name():
    """"Dillon Gabriel injured reserve" was on the page, and the bucket name
    "doubtful" was printed for a player the report listed as questionable."""
    assert notes.STATUS_PHRASES["injured reserve"] == "on injured reserve"
    named = notes._designations([("Dillon Gabriel", "Injured Reserve", 0.0)],
                                fallback="out")
    assert named == ["Dillon Gabriel on injured reserve"]
    # The official status wins over the bucket the report sorted him into.
    uncertain = notes._designations([("Jacob Parrish", "Questionable", 0.65)],
                                    fallback="doubtful", with_chance=True)
    assert uncertain == ["Jacob Parrish questionable (65% to play)"]


def test_no_player_phrasing_assumes_the_measure_is_unnamed():
    """"is elite here on EPA per target" -- "here" stands in for the measure,
    so a frame that also names it says the same thing twice."""
    for _, name, phrasings in voice.PLAYER.bands:
        for phrase in phrasings:
            assert not phrase.endswith(" here"), f"{name}: {phrase}"


def test_the_likeliest_exact_margins_come_back_likeliest_first():
    """The NFL's key numbers are why the margin distribution is empirical and
    not normal, so the order must not depend on dict insertion."""
    game = _projected(key_numbers={7: 0.09, 3: 0.11, 10: 0.05, 6: 0.05})
    assert game.key_number_odds == ((3, 0.11), (7, 0.09), (6, 0.05), (10, 0.05))


def test_a_model_knows_whether_it_beat_the_close_and_the_baseline():
    from browns_report.insight import projection as pj

    better = pj.Backtest(seasons=(2012, 2025), games=3700, margin_error=9.4,
                         market_margin_error=9.6, log_loss=0.64,
                         baseline_log_loss=0.69)
    assert better.beats_market is True and better.beats_baseline is True
    worse = pj.Backtest(seasons=(2012, 2025), games=3700, margin_error=9.8,
                        market_margin_error=9.6)
    assert worse.beats_market is False
    # With nothing to compare against, it claims nothing.
    assert worse.beats_baseline is None


@pytest.mark.parametrize("status", [None, float("nan"), "", "   "])
def test_a_missing_designation_falls_back_rather_than_crashing(status):
    """A designation arrives from the injury frame as NaN when there is none,
    and NaN is truthy -- so `status or fallback` handed a float to `.strip()`
    and the week 1 build died on it."""
    assert notes._designations([("A Player", status, 0.2)],
                               fallback="out") == ["A Player out"]


def test_a_page_never_prints_the_same_sentence_twice(ledger):
    """A vocabulary is finite, so on a long page the phrasings cycle. Rendering
    the identical finding twice must still produce two different sentences."""
    found = findings.team_findings(
        [_row("a", "Two-minute EPA per play", "CLE", -0.067, 31)], "CLE")[0]
    said = [notes.team_sentence(found, ledger) for _ in range(4)]
    assert len(set(said)) == len(said), said


@pytest.mark.parametrize("model_error, market_error, verdict", [
    (9.8, 9.6, "worse than"),        # trails the close: said plainly
    (9.62, 9.6, "roughly level with"),
    (9.4, 9.6, "better than"),
])
def test_the_backtest_verdict_is_stated_precisely(model_error, market_error, verdict):
    """"no better than" was softer than the truth when the model trailed the line."""
    from browns_report.insight import projection as pj

    text = notes.backtest_sentence(pj.Backtest(seasons=(2012, 2025), games=3829,
                                               margin_error=model_error,
                                               market_margin_error=market_error))
    assert verdict in text
    # A finished span of seasons is reported in the past tense.
    assert " is " not in text and "was off by" in text


def test_a_disagreement_carries_its_held_out_record_and_never_reads_as_an_edge(ledger):
    """Held out, a model-market gap of 4.5 to 6 points landed on the model's side
    49.1% of the time -- the gap is where the model is most wrong, not a signal."""
    from browns_report.insight import projection as pj

    record = pj.Disagreement(low=4.5, high=6.0, games=169, model_side_rate=0.491,
                             model_error=11.3, market_error=10.4)
    sentence = notes.disagreement_sentence(record, ledger, subject="CLE@TB")
    assert "4.5 to 6 points" in sentence and "49.1%" in sentence and "169 games" in sentence
    assert "coin flip" in sentence and "52.4%" in sentence
    game = _projected(market_margin=8.5, margin=3.9, disagreement=record)
    text = " ".join(notes.projection_note(game, voice.Ledger()))
    assert "49.1%" in text


def test_a_winning_record_is_still_not_called_proof(ledger):
    from browns_report.insight import projection as pj

    record = pj.Disagreement(low=6.0, high=None, games=79, model_side_rate=0.56,
                             model_error=13.3, market_error=11.4)
    sentence = notes.disagreement_sentence(record, ledger, subject="X@Y")
    assert "6 or more points" in sentence and "not proof" in sentence


def test_every_disagreement_phrasing_names_its_games_once():
    """"across 169 games held-out games" -- the count already carries its noun."""
    from browns_report.insight import projection as pj

    record = pj.Disagreement(low=4.5, high=6.0, games=169, model_side_rate=0.491,
                             model_error=11.3, market_error=10.4)
    ledger = voice.Ledger()
    said = {notes.disagreement_sentence(record, ledger, subject="CLE@TB")
            for _ in voice.DISAGREEMENT_TEMPLATES}
    assert len(said) == len(voice.DISAGREEMENT_TEMPLATES)
    for sentence in said:
        assert len(re.findall(r"\bgames?\b", sentence)) == 1, sentence


def test_the_drivers_follow_the_margin_they_divide():
    """A driver says "2.0 points of that"; after the total or the market line,
    "that" pointed at the wrong number."""
    from browns_report.insight import projection as pj

    drivers = (pj.Driver(label="Team strength from results", points=2.0),
               pj.Driver(label="Home field", points=2.0))
    game = _projected(margin=3.9, drivers=drivers)
    first = notes.projection_note(game, voice.Ledger())[0]
    assert first.index("Team strength") < first.index("The total projects")
    assert first.index("Home field") < first.index("The total projects")


def test_a_health_pronoun_never_dangles_after_a_preposition(ledger):
    """"TB is short a contributor at cornerback -- 93.6% of their usual snaps"
    had no plural for "their" to refer to."""
    for template in voice.HEALTH_TEMPLATES:
        if "{preposition}" in template:
            assert "{pronoun}" not in template, template


def test_a_market_line_read_before_kickoff_is_never_called_the_close():
    """Every build runs before kickoff, so the line it reads has not closed."""
    for margin, market in ((3.9, 8.5), (-2.6, 2.5), (8.2, 8.5)):
        text = " ".join(notes.projection_note(
            _projected(margin=margin, market_margin=market), voice.Ledger()))
        assert not re.search(r"\bthe close\b|\bclosed\b|\bclosing\b", text.lower()), text


@pytest.mark.parametrize("margin, market, opposite", [
    (2.6, -2.5, True), (-3.0, 1.5, True), (3.9, 8.5, False), (-4.0, -7.0, False)])
def test_the_note_says_when_the_model_and_market_pick_different_favorites(
        margin, market, opposite):
    market_paragraph = notes.projection_note(
        _projected(margin=margin, market_margin=market), voice.Ledger())[1]
    said = any(sides[:20].lower() in market_paragraph.lower()
               for sides in voice.MARKET_SIDES_TEMPLATES)
    assert said == opposite, market_paragraph
