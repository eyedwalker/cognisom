"""The peptides the tumour displays are the ones the T cells are given.

THE DEFECT. ``ImmuneModule`` took a config key, ``tcell_target_peptides``,
as the only way to say which neoantigen its T cells are specific for, and
it called ``assign_cognate`` for each. Nothing outside ``immune_module.py``
ever set that key -- it defaulted to ``()`` in every run, including every
run the dashboard starts. Meanwhile the pipeline predicts this patient's
neoantigens, scores them against this patient's HLA, ranks them, and the
cancer cells carry the survivors in ``mhc1_displayed_peptides``.

Two finished halves and no wire between them, which is the defect shape
``EngineRunner._link_modules`` already documents for the molecular link:
"The platform's headline capability was unreachable from the dashboard
because of one absent wire, while the closed-loop test passed because it
does this linking by hand."

So the test that matters most here is the LAST one, which asserts the call
site exists. A unit test of the method would have passed on the broken
code too, because the method is not what was missing.

WHY IT IS STILL INERT. The shipped ``tcr_specificity`` is ``hash``, and
under the hash gate ``assign_cognate`` refuses: that gate recognises every
peptide already, so an assignment would promise a targeting experiment and
deliver nothing. Measured before this change, flipping the default to
``cognate`` on its own fails 34 tests in 13 files -- because nothing
assigned anything, so the tumour became invisible to every T cell. This
change supplies the assignment; flipping the default is separate and
carries that re-baseline.
"""

from __future__ import annotations

import ast
import inspect
import pathlib

import numpy as np
import pytest

from cognisom.engine.py.immune import mhc_loading as ml
from cognisom.engine.py.immune.mhc_loading import MHCPresentation
from cognisom.engine.py.immune.tcr_repertoire import (
    SPECIFICITY_COGNATE, SPECIFICITY_HASH)
from cognisom.modules.immune_module import ImmuneModule


def _pres(seq, score):
    """One presentation of ``seq`` with composite score ``score``."""
    pep = ml.Peptide(
        sequence=seq, source_gene="G", length=len(seq), is_mutant=True,
        wild_type_sequence=seq, mutation_label="M1X",
        anchor_position_in_peptide=2, parent_position_1based=1,
        cleavage_score=0.6)
    return MHCPresentation(peptide=pep, hla_allele="HLA-A*02:01",
                           ic50_nm=50.0, binding_level="strong",
                           presentation_score=score)


class _Cell:
    def __init__(self, cell_type, presentations=()):
        self.cell_type = cell_type
        self.mhc1_displayed_peptides = list(presentations)


class _Cellular:
    def __init__(self, cells):
        self.cells = dict(enumerate(cells))


def _module(specificity, cells, **cfg):
    m = ImmuneModule({"tcr_specificity": specificity, **cfg})
    m.initialize()
    m.set_cellular_module(_Cellular(cells))
    return m


# ── the default run is unchanged, and says so ────────────────────────


def test_the_hash_gate_assigns_nothing_and_reports_why():
    """This change must move no shipped run. The hash gate is the
    default, and under it nothing is assigned."""
    m = _module(SPECIFICITY_HASH, [_Cell("cancer", [_pres("SIINFEKL", 0.9)])])
    report = m.target_the_displayed_peptides()
    assert report["targeted"] == {}
    assert report["peptides_displayed"] == 1, (
        "the peptide should still be COUNTED; only the assignment is refused")
    assert "hash" in report["reason"] and "nothing" in report["reason"].lower()
    assert m._tcr_repertoire.cognate_targets() == {}


def test_the_shipped_default_is_still_the_hash_gate():
    """If this fails, the re-baseline in the commit message is due."""
    assert ImmuneModule({}).tcr_specificity == SPECIFICITY_HASH


# ── under the cognate gate, the tumour's peptides arrive ─────────────


def test_a_displayed_peptide_gets_a_clone():
    m = _module(SPECIFICITY_COGNATE,
                [_Cell("cancer", [_pres("SIINFEKL", 0.9)])])
    report = m.target_the_displayed_peptides()
    assert list(report["targeted"]) == ["SIINFEKL"]
    assert report["targeted"]["SIINFEKL"]["clones"], "no clone was assigned"
    assert "SIINFEKL" in m._tcr_repertoire.cognate_targets()


def test_a_peptide_no_cell_displays_gets_nothing():
    """The honest reading of an undisplayed neoantigen."""
    m = _module(SPECIFICITY_COGNATE, [_Cell("cancer", [])])
    report = m.target_the_displayed_peptides()
    assert report["targeted"] == {}
    assert "displaying" in report["reason"]


def test_only_cancer_cells_are_read():
    """A normal cell carrying a presentation is not a target source."""
    m = _module(SPECIFICITY_COGNATE,
                [_Cell("normal", [_pres("SIINFEKL", 0.9)])])
    assert m.target_the_displayed_peptides()["targeted"] == {}


def test_one_peptide_on_many_cells_is_one_target():
    cells = [_Cell("cancer", [_pres("SIINFEKL", 0.5)]) for _ in range(7)]
    report = _module(SPECIFICITY_COGNATE, cells).target_the_displayed_peptides()
    assert list(report["targeted"]) == ["SIINFEKL"]


def test_the_strongest_presentation_of_a_peptide_decides_its_rank():
    """Displayed twice at different scores, the better one ranks it.

    THE BETTER SCORE COMES FIRST on purpose. With the weaker one last,
    "keep the best" and "keep whichever was seen last" give the same
    answer, and a mutation from one to the other survived this test. The
    order here is the only thing that separates them.
    """
    cells = [_Cell("cancer", [_pres("AAAAAAAAA", 0.95)]),
             _Cell("cancer", [_pres("AAAAAAAAA", 0.2)]),
             _Cell("cancer", [_pres("CCCCCCCCC", 0.5)])]
    report = _module(SPECIFICITY_COGNATE, cells).target_the_displayed_peptides()
    assert report["targeted"]["AAAAAAAAA"]["presentation_score"] == pytest.approx(0.95)
    # ... so with room for one, the twice-displayed peptide wins.
    one = _module(SPECIFICITY_COGNATE, cells).target_the_displayed_peptides(limit=1)
    assert list(one["targeted"]) == ["AAAAAAAAA"]


def test_targets_are_ranked_by_presentation_score():
    """The score the TESLA benchmark measured this pipeline on, not a new
    choice of ranking."""
    cells = [_Cell("cancer", [_pres("AAAAAAAAA", 0.30),
                              _pres("CCCCCCCCC", 0.95),
                              _pres("DDDDDDDDD", 0.60)])]
    report = _module(SPECIFICITY_COGNATE, cells).target_the_displayed_peptides()
    assert list(report["targeted"]) == ["CCCCCCCCC", "DDDDDDDDD", "AAAAAAAAA"]


def test_the_limit_keeps_the_best():
    cells = [_Cell("cancer", [_pres("AAAAAAAAA", 0.30),
                              _pres("CCCCCCCCC", 0.95),
                              _pres("DDDDDDDDD", 0.60)])]
    report = _module(SPECIFICITY_COGNATE, cells).target_the_displayed_peptides(limit=2)
    assert list(report["targeted"]) == ["CCCCCCCCC", "DDDDDDDDD"]


# ── it must not disturb the run it is inserted into ──────────────────


def test_assigning_draws_nothing_from_the_global_stream():
    """A target assignment that consumed randomness would shift every
    later event in the run, making two targeting runs incomparable for a
    reason that has nothing to do with the target."""
    cells = [_Cell("cancer", [_pres("SIINFEKL", 0.9),
                              _pres("GILGFVFTL", 0.8)])]
    m = _module(SPECIFICITY_COGNATE, cells)
    before = np.random.get_state()[2]
    m.target_the_displayed_peptides()
    assert np.random.get_state()[2] == before, (
        "the assignment consumed numpy's global stream")


def test_the_same_tumour_targets_the_same_clones_twice():
    cells = [_Cell("cancer", [_pres("SIINFEKL", 0.9)])]
    a = _module(SPECIFICITY_COGNATE, cells).target_the_displayed_peptides()
    b = _module(SPECIFICITY_COGNATE, cells).target_the_displayed_peptides()
    assert a["targeted"] == b["targeted"]


# ── THE ONE THAT WOULD HAVE CAUGHT THE ORIGINAL DEFECT ───────────────


def test_the_engine_runner_actually_calls_it():
    """A method nothing calls is the defect this change fixes.

    An AST scan of EngineRunner.build, not a grep of the file and not a
    unit test of the method: the method worked before this change too.
    What was missing was a caller on the path a dashboard run takes.
    """
    from cognisom.dashboard import engine_runner as er

    tree = ast.parse(pathlib.Path(er.__file__).read_text())
    calls = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "target_the_displayed_peptides" in calls, (
        "EngineRunner never calls target_the_displayed_peptides, so the "
        "patient's peptides do not reach the T cells in a dashboard run -- "
        "which is the entire defect this file exists for")


def test_it_is_called_after_the_peptides_exist():
    """Order matters and cannot be assumed.

    The repertoire is built in initialize(), which runs BEFORE
    present_patient_mutations(), so a call placed at construction time
    would find nothing displayed. This asserts the call follows
    presentation in build()'s source order.
    """
    from cognisom.dashboard import engine_runner as er

    src = inspect.getsource(er.EngineRunner.build)
    present = src.find("present_patient_mutations")
    target = src.find("target_the_displayed_peptides")
    assert present != -1 and target != -1, (present, target)
    assert present < target, (
        "the peptides are targeted before presentation has put any on a "
        "cell, so nothing will be found")


# ── what the clone count is, and is not ──────────────────────────────


def test_one_clone_is_enough_for_every_t_cell_to_recognise():
    """``tcell_target_clones`` is not a precursor frequency.

    The obvious reading -- more clones, more T cells that can see the
    tumour -- is wrong, and worth a test because someone will try to
    source this key as a frequency. Recognition is a property of the
    REPERTOIRE: ``_recognize`` calls ``best_match(presentation)`` and
    passes no immune cell. So one assigned clone already answers for
    every tumour-reactive T cell, and raising the count changes only
    WHICH clone answers (``_cognate_match`` takes the most abundant),
    hence whose exhaustion counter the engagements land on.

    The share of intratumoral CD8 T cells that recognise the tumour is a
    different parameter with its own source: Scheper 2019, PMID
    30510250, reached through ``tcell_tumour_reactive_fraction``.
    """
    cells = [_Cell("cancer", [_pres("SIINFEKL", 0.9)])]
    one = _module(SPECIFICITY_COGNATE, cells, tcell_target_clones=1)
    one.target_the_displayed_peptides()
    many = _module(SPECIFICITY_COGNATE, cells, tcell_target_clones=25)
    many.target_the_displayed_peptides()

    pres = _pres("SIINFEKL", 0.9)
    assert one._tcr_repertoire.best_match(pres).is_recognized
    assert many._tcr_repertoire.best_match(pres).is_recognized, (
        "25 clones recognise; so does 1 -- that is the point")
    assert len(one._tcr_repertoire.cognate_targets()["SIINFEKL"]) == 1
    assert len(many._tcr_repertoire.cognate_targets()["SIINFEKL"]) == 25


def test_the_clone_count_is_documented_as_not_a_frequency():
    """A comment, asserted, because the category error is the risk."""
    import inspect

    from cognisom.modules import immune_module

    src = inspect.getsource(immune_module.ImmuneModule.__init__)
    assert "NOT A PRECURSOR FREQUENCY" in src
    assert "30510250" in src, (
        "the comment should point at the parameter that IS the share of "
        "tumour-reactive T cells")
