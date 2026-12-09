"""The mechanism figure's grid IS the product, and says only display.

``/?page=biousd`` shows a second committed PNG above the tissue figure:
four single cells, each drawn as 100 squares, where the count of dark
squares is ``bio:cell:mhc1 x bio:cell:peptideOccupancy`` on a 0-100
scale. A product shown as an area only means anything if the area is
actually the product, so that is the first thing checked here.

Three further things can go wrong silently and are each pinned below.

The figure makes a FACTORIAL claim -- that after the healthy reference,
each neighbouring pair changes exactly one thing. That is a property of
which cells were picked, not of the drawing, and it breaks the moment
the selection rule is edited. Cards 2 and 3 being ONE cell is checkable
rather than decorative: the card records ``bio:cell:id``.

The figure makes a NEGATIVE claim -- that no cell here takes the
class-I-loss route, because ``FOUNDER_HLA_LOH_FRACTION`` defaults to
0.0. If that default ever changes, the footnote becomes false while the
picture still renders, so the default is pinned to the constant rather
than to the sentence.

And the figure must not claim death. Occupancy multiplies the T-cell
kill signal in ``tcell_kill.py`` but is OFF by default in shipped
presets, and the shipped recognition gate treats every peptide as
recognised -- so a dark square means a clone COULD engage the cell, and
a verdict that said "dies" would be asserting something the engine does
not compute.

What is NOT checked here: that the pixels look right. Nothing
mechanical can check that.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
ASSETS = REPO / "cognisom" / "dashboard" / "assets"
MANIFEST = ASSETS / "target_figures.json"
FIGURE = ASSETS / "why_a_cell_is_visible.png"
PAGE = REPO / "cognisom" / "dashboard" / "_pages" / "45_biousd.py"
SCRIPT = REPO / "scripts" / "render_target_figures.py"

#: The grid is a hundred squares. Pinned because every count below is
#: expressed out of it, and because the caption says "of 100".
GRID_N = 100


@pytest.fixture(scope="module")
def cards():
    assert MANIFEST.is_file(), f"{MANIFEST.name} is missing"
    facts = json.loads(MANIFEST.read_text())
    assert "cards" in facts, (
        "the manifest has no 'cards' block, so the page's caption for the "
        "mechanism figure has nothing to read and falls back to the "
        "numberless tail -- silently")
    return facts["cards"]


# ── the asset is there and is what it claims ─────────────────────────

def test_the_figure_is_committed_and_is_a_real_png():
    assert FIGURE.is_file(), f"{FIGURE.name} is not committed"
    head = FIGURE.read_bytes()[:8]
    assert head == b"\x89PNG\r\n\x1a\n", (
        f"{FIGURE.name} is not a PNG ({head!r}); an LFS pointer or a "
        "truncated write would render as a broken image")
    assert FIGURE.stat().st_size > 20_000, (
        f"{FIGURE.name} is {FIGURE.stat().st_size} bytes -- too small to "
        "be the rendered figure")


def test_there_are_four_cards():
    facts = json.loads(MANIFEST.read_text())
    assert len(facts["cards"]) == 4, (
        f"the figure draws 4 cards, the manifest records "
        f"{len(facts['cards'])}; the picture and its caption have parted "
        "company")


# ── the grid is the arithmetic it claims to be ───────────────────────

def test_the_dark_squares_are_the_product_of_the_two_columns(cards):
    """The figure's whole claim: count the dark squares and you have read
    mhc1 x peptideOccupancy."""
    for card in cards:
        expected = round(card["mhc1"] * card["occupancy"] * GRID_N)
        assert card["holding"] == expected, (
            f"{card['title']}: {card['holding']} dark squares drawn but "
            f"mhc1 {card['mhc1']:.4f} x occupancy {card['occupancy']:.4f} "
            f"= {card['visible']:.4f}, which is {expected} squares. The "
            "count a reader takes off the picture is not the product.")


def test_the_present_squares_are_this_cells_class_one(cards):
    for card in cards:
        # min(): the grid tops out at a healthy cell's worth, and normal
        # class I runs a little over 1.0 in this run.
        expected = round(min(card["mhc1"], 1.0) * GRID_N)
        assert card["present"] == expected, (
            f"{card['title']}: {card['present']} squares drawn as class I "
            f"but mhc1 is {card['mhc1']:.4f}")


def test_the_three_states_are_nested_not_overlapping(cards):
    """holding is a subset of present is a subset of the grid."""
    for card in cards:
        assert 0 <= card["holding"] <= card["present"] <= GRID_N, (
            f"{card['title']}: holding {card['holding']}, present "
            f"{card['present']}, grid {GRID_N} -- a cell cannot load more "
            "of one peptide than it has class I to load it onto")


def test_occupancy_and_class_one_are_fractions(cards):
    for card in cards:
        assert 0.0 <= card["occupancy"] <= 1.0, (
            f"{card['title']}: occupancy {card['occupancy']} is not a share")
        assert card["mhc1"] >= 0.0, (
            f"{card['title']}: negative class I")


# ── the factorial claim: each pair changes exactly one thing ─────────

def test_the_middle_two_cards_are_the_same_cell(cards):
    """The 'same cell, two peptides' claim, checked rather than asserted."""
    tight, weak = cards[1], cards[2]
    assert tight["cell"] == weak["cell"], (
        f"the figure says 'the same cell' but card 2 is cell "
        f"{tight['cell']} and card 3 is cell {weak['cell']}")
    assert tight["mhc1"] == weak["mhc1"], (
        f"same cell, but class I differs between the cards "
        f"({tight['mhc1']} vs {weak['mhc1']}) -- then the pair is not "
        "isolating loading after all")
    assert tight["peptide"] != weak["peptide"], (
        "both cards show the same peptide, so the pair demonstrates "
        "nothing about loading")


def test_the_occupancy_pair_differs_only_in_loading(cards):
    tight, weak = cards[1], cards[2]
    assert weak["occupancy"] < tight["occupancy"], (
        f"the weak binder loads {weak['occupancy']:.3f} and the tight one "
        f"{tight['occupancy']:.3f}; the card titled 'weak binder' is not "
        "the one that loads less")


def test_the_carriage_pair_differs_only_in_carriage(cards):
    """Cards 2 and 4 are both cancer cells shown for the SAME peptide."""
    carrier, absent = cards[1], cards[3]
    assert carrier["kind"] == absent["kind"] == "cancer"
    assert carrier["peptide"] and not absent["peptide"], (
        "the pair meant to isolate carriage does not contrast a carrier "
        "with a non-carrier")
    assert absent["occupancy"] == 0.0 and absent["holding"] == 0, (
        "a cell that does not carry the variant is displaying some of "
        "its peptide")
    # Not equality: these are two different cells and class I varies a
    # little between them. The claim is that carriage, not class I, is
    # what changed -- so the class I difference must stay negligible
    # beside the carriage difference.
    assert abs(carrier["mhc1"] - absent["mhc1"]) < 0.02, (
        f"class I differs by {abs(carrier['mhc1'] - absent['mhc1']):.4f} "
        "between the two cancer cells, so this pair is no longer "
        "isolating carriage")


def test_the_healthy_reference_displays_nothing(cards):
    healthy = cards[0]
    assert healthy["kind"] == "normal", (
        "the first card is meant to be the healthy reference")
    assert healthy["holding"] == 0 and healthy["occupancy"] == 0.0, (
        "a healthy cell is displaying a neoantigen")
    assert healthy["mhc1"] > cards[1]["mhc1"], (
        f"the healthy cell's class I ({healthy['mhc1']:.3f}) is not above "
        f"the cancer cell's ({cards[1]['mhc1']:.3f}), so the figure's "
        "first comparison shows nothing")


# ── the negative claim about class-I loss ────────────────────────────

def test_the_hla_loh_route_really_is_off_by_default():
    """The footnote explains the absent fourth route by naming this
    default. If the default moves, the footnote is false while the
    picture still renders."""
    from cognisom.engine.py.immune import escape_variation

    assert escape_variation.FOUNDER_HLA_LOH_FRACTION.value == 0.0, (
        "FOUNDER_HLA_LOH_FRACTION is no longer 0.0, so cells CAN take "
        "the class-I-loss route and the figure's footnote -- which says "
        "no cell here does -- is now wrong")


def test_the_footnote_names_the_constant_it_depends_on():
    text = SCRIPT.read_text()
    assert "FOUNDER_HLA_LOH_FRACTION" in text, (
        "the figure explains why no cell loses class I; if it stops "
        "naming the constant, a reader cannot check the claim")


# ── the figure claims display, never death ───────────────────────────

def test_no_card_claims_the_cell_dies(cards):
    """Occupancy is off by default in the kill path and the shipped
    recognition gate ignores affinity, so 'dies' would be asserting
    something the engine does not compute."""
    forbidden = re.compile(r"\b(dies|died|killed|kills|destroy)\b", re.I)
    for card in cards:
        for field in ("verdict", "note", "title"):
            hit = forbidden.search(card[field])
            assert hit is None, (
                f"{card['title']}: the {field} says {hit.group(0)!r}. The "
                "figure shows what a cell DISPLAYS; whether a T cell "
                "kills it depends on a gate that is off by default")


def test_the_figure_carries_the_display_not_death_caveat():
    text = SCRIPT.read_text()
    assert "DISPLAY, not death" in text, (
        "the caveat distinguishing display from killing is gone; without "
        "it a dark square reads as a dead cell")


def test_the_occupancy_gate_really_is_off_by_default():
    """What the caveat asserts about the engine, checked at the source."""
    module = (REPO / "cognisom" / "modules" / "immune_module.py").read_text()
    assert "self.config.get('peptide_occupancy', False)" in module, (
        "peptide_occupancy is no longer defaulted to False, so the "
        "figure's caveat -- that occupancy does not reach the kill "
        "decision in shipped presets -- may now be wrong")


# ── the page shows it and does not type its numbers ──────────────────

def test_the_page_shows_the_mechanism_figure():
    page = PAGE.read_text()
    assert "why_a_cell_is_visible.png" in page, (
        "the page does not reference the figure, so it is committed and "
        "never rendered")


def test_the_page_shows_mechanism_before_consequence():
    """The decomposition explains the tissue map, so it comes first."""
    page = PAGE.read_text()
    # The IMAGE calls, not the guard above one of them: a test anchored
    # on `_MECHANISM_PNG.exists()` passes while the picture it guards
    # sits below the tissue figure.
    mechanism = page.index("st.image(str(_MECHANISM_PNG)")
    tissue = page.index("st.image(str(_TARGETS_PNG)")
    assert mechanism < tissue, (
        "the tissue figure now precedes the decomposition that explains "
        "it, so a reader meets the pale cells before the reason for them")


def test_the_page_types_none_of_the_cards_cell_ids(cards):
    """Same rule as the tissue caption: a number typed under a committed
    picture goes stale the first time it is redrawn.

    Cell ids are what this can check. A card's counts are 0, 6 and 32,
    which appear in a page of code for a hundred innocent reasons; a
    four-digit cell id does not.
    """
    page = PAGE.read_text()
    for card in cards:
        assert card["cell"] not in page, (
            f"the page types cell id {card['cell']!r}, which belongs to "
            "the run and must be read from the manifest")


def test_a_cell_displaying_nothing_records_no_affinity(cards):
    """The manifest is read as provenance. A healthy cell carrying the
    stage's allele and IC50 would be telling a reader it displays a
    peptide it does not have."""
    for card in cards:
        if card["peptide"]:
            continue
        for field in ("allele", "ic50_nm", "gene"):
            assert card[field] is None, (
                f"{card['title']} displays no peptide but records "
                f"{field}={card[field]!r}, which belongs to the stage it "
                "was read from, not to this cell")


def test_the_candidate_rows_break_ties_deterministically():
    """Two peptides tie at the same predicted IC50 in this run. sorted()
    is stable over a Counter built by iterating a SET of sequences, and
    set order over strings moves with the per-process hash seed -- so
    without a tie-break the manifest, and any figure drawn from a slice
    of it, differ between two runs of the SAME seed."""
    rows = json.loads(MANIFEST.read_text())["rows"]
    keys = [(r["ic50_nm"], r["peptide"]) for r in rows]
    assert keys == sorted(keys), (
        "the candidate rows are not in (affinity, peptide) order, so a "
        "tie resolves differently from run to run")


# ── rendered, not just parsed ────────────────────────────────────────
#
# Every static check above reads the page as TEXT. This page has a
# history of passing exactly that kind of check while failing for a real
# visitor: `__file__` resolves differently under exec() than it does
# when AppTest runs the file as a script, and a whole figure section
# once rendered nowhere real with a green lane. So the figure has to be
# seen to render, and its caption seen to carry the run's numbers.

def _render():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PAGE), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_the_page_really_renders_two_figures(cards):
    at = _render()
    images = at.get("imageContainer") or at.get("image")
    assert len(images) >= 2, (
        f"the Bio-USD page rendered {len(images)} image(s); the "
        "decomposition and the tissue map are two, so one of them did "
        "not run for a visitor even though both files are committed")


def test_the_rendered_caption_carries_the_cards_numbers(cards):
    """The counts a reader takes off the picture, read from the manifest
    and actually emitted by the page -- not merely present in source."""
    at = _render()
    captions = "\n".join(c.value for c in at.caption)

    counts = ", ".join(str(c["holding"]) for c in cards)
    assert counts in captions, (
        f"the rendered captions do not contain {counts!r}, so the "
        "mechanism figure's caption fell back to its numberless tail")

    shared = cards[1]["cell"]
    assert shared in captions, (
        f"the caption does not name cell {shared}, so the claim that the "
        "middle two panels are one cell is made only by the picture")
    assert "Research use only" in captions
