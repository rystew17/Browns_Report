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

from browns_report.insight import notes, voice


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
    first = voice.Ledger().describe(voice.CONFIDENCE, 0.9, subject="CLE", aspect="epa")
    assert first
    for _ in range(25):
        assert voice.Ledger().describe(
            voice.CONFIDENCE, 0.9, subject="CLE", aspect="epa") == first


def test_the_wording_survives_a_new_process():
    """Python salts `str.__hash__` per process, so a hash-based picker words the
    same report differently on every run. The picker uses zlib.crc32."""
    code = ("from browns_report.insight import voice;"
            "print(voice.Ledger().describe(voice.CONFIDENCE, 0.9, subject='CLE', aspect='epa'))")
    seen = {subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, check=True).stdout.strip()
            for _ in range(2)}
    assert len(seen) == 1, seen


def test_the_page_exhausts_its_vocabulary_before_repeating(ledger):
    """Every phrasing in a band is used before any repeats."""
    band = dict((name, phrasings) for _, name, phrasings in voice.CONFIDENCE.bands)["commanding"]
    said = [ledger.describe(voice.CONFIDENCE, 0.9, subject=f"club{i}", aspect="epa")
            for i in range(len(band))]
    assert len(set(said)) == len(band)


def test_variety_never_changes_the_claim(ledger):
    """Every phrasing the ledger hands back for one value is from one band."""
    band_name = ledger.band_of(voice.CONFIDENCE, 0.9)
    options = dict((name, set(p)) for _, name, p in voice.CONFIDENCE.bands)[band_name]
    for i in range(12):
        assert ledger.describe(voice.CONFIDENCE, 0.9, subject=f"c{i}", aspect="a") in options


def test_bands_follow_the_value():
    assert voice.CONFIDENCE.band(0.9)[0] == "commanding"
    assert voice.CONFIDENCE.band(0.6)[0] == "slight"
    assert voice.CONFIDENCE.band(0.5)[0] == "coinflip"
    assert voice.CONFIDENCE.band(None) is None
    assert voice.MARKET_GAP.band(4.6)[0] == "wide"
    assert voice.MARKET_GAP.band(0.4)[0] == "aligned"


# ---------------------------------------------------------------------------
# Every template against every phrasing
# ---------------------------------------------------------------------------

# One set of fields per bank, covering every field its templates use.
BANK_FIELDS = {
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
}

# Which scale's phrasings each bank has to read well with.
BANK_SCALE = {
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


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------


def test_an_acronym_label_is_not_lower_cased_mid_sentence():
    from browns_report.insight import grammar as g
    assert g.lower_first("EPA per target") == "EPA per target"
    assert g.lower_first("Yards per carry") == "yards per carry"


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
    assert "Tampa Bay" in text and "8.2" in text   # clubs by name, as the story names them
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


class _Game:
    season = 2026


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
