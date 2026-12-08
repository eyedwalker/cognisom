"""Bio-USD 0.5.0: which cells display a neoantigen, and how strongly.

The engine already knew this per cell -- ``CellState``'s
``mhc1_displayed_peptides`` carries an ``MHCPresentation`` per peptide,
with its predicted affinity, and daughters inherit it -- and nothing
exported it. A viewer could colour a tissue by surface class I but not
by *the peptide the T cells are actually hunting*, which is the thing a
target-selection question is about.

0.5.0 adds the pair:

  ``bio:cell:peptide``           token[]   the sequence, or "" for none
  ``bio:cell:peptideOccupancy``  float[]   share of class I carrying it

They are a PAIR on purpose. What a T cell specific for one peptide can
see is ``bio:cell:mhc1 * bio:cell:peptideOccupancy``: a cell can go dark
either by shedding class I from its surface (hypoxia, per
``test_hypoxia_dims_the_surface_not_the_gene``) or by loading little of
that peptide onto the class I it still has, and those are different
biology with different consequences. One number could not tell them
apart.

THE CENTRAL CLAIM HERE IS ABOUT THE EMPTY TOKEN. A cancer cell that
lacks the variant presents none of the neoantigen, and that is a
MEASUREMENT -- it is what separates the carriers from the rest in space,
which is the whole point of drawing it. It is NOT the same as the
primvar being absent, which means the engine never modelled peptide
presentation. A truthiness test (``if p:``) would have conflated them
and silently turned every measured zero into missing data, so the tests
below pin the distinction from both sides.
"""
from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cognisom.biousd import standard as biousd
from cognisom.biousd import usd_writer
from cognisom.biousd.standard.vocabulary import (
    CELL_PRIMVARS,
    PRIMVARS_BY_NAME,
    VERSION,
)
from cognisom.engine.py.immune.mhc_loading import occupancy_from_ic50

#: The tight and loose binders measured in
#: ``validation/affinity_changes_the_outcome``, same coverage, 39.7x
#: apart in predicted affinity.
TIGHT, TIGHT_NM = "YLVSCKITV", 12.1
LOOSE_NM = 480.3
OTHER = "MLENYRNLF"


def _pres(seq, ic50):
    return NS(peptide=NS(sequence=seq), ic50_nm=ic50)


def _cells():
    """Four cells spanning every case the primvars must express."""
    return [
        # displays the target, tightly
        NS(position=(0, 0, 0), cell_type="cancer", cell_id=0, scale_um=10.0,
           mhc1_surface=0.8, mhc1_displayed_peptides=[_pres(TIGHT, TIGHT_NM)]),
        # displays the target, weakly
        NS(position=(20, 0, 0), cell_type="cancer", cell_id=1, scale_um=10.0,
           mhc1_surface=0.8, mhc1_displayed_peptides=[_pres(TIGHT, LOOSE_NM)]),
        # a cancer cell WITHOUT the variant: presents none of it
        NS(position=(40, 0, 0), cell_type="cancer", cell_id=2, scale_um=10.0,
           mhc1_surface=0.8, mhc1_displayed_peptides=[_pres(OTHER, 20.0)]),
        # a normal cell, full class I, nothing displayed
        NS(position=(60, 0, 0), cell_type="normal", cell_id=3, scale_um=10.0,
           mhc1_surface=1.0, mhc1_displayed_peptides=[]),
    ]


def _write(tmpdir, cells, **kw):
    path = os.path.join(tmpdir, "peptide.usdc")
    result = usd_writer.write_cells(
        path, cells, geometry=False, camera=False, **kw)
    return path, result


@pytest.fixture
def written():
    with tempfile.TemporaryDirectory() as d:
        path, result = _write(d, _cells(), peptide=TIGHT)
        info = biousd.read_stage(path)
        report = biousd.validate(path)
        yield NS(path=path, result=result, info=info, report=report,
                 table=info.populations[0], tmp=d)


# ── the vocabulary ────────────────────────────────────────────────────

def test_the_vocabulary_declares_the_pair():
    assert tuple(int(n) for n in VERSION.split(".")) >= (0, 5, 0), VERSION
    pep = PRIMVARS_BY_NAME["bio:cell:peptide"]
    occ = PRIMVARS_BY_NAME["bio:cell:peptideOccupancy"]
    assert pep.usd_type == "token[]" and pep.required is False
    assert occ.usd_type == "float[]" and occ.required is False
    assert occ.minimum == 0.0
    # A free sequence, not a closed set: a neoantigen is whatever the
    # patient's genome produced.
    assert pep.tokens is None, (
        "the peptide must not be constrained to a token list")
    assert {"bio:cell:id", "bio:cell:type"} == {
        p.name for p in CELL_PRIMVARS if p.required}, (
        "adding optional primvars must not change what conformance "
        "requires, or every older file stops conforming")


def test_the_description_says_the_pair_multiplies():
    occ = PRIMVARS_BY_NAME["bio:cell:peptideOccupancy"].description
    assert "bio:cell:mhc1" in occ and "multipl" in occ, (
        "a consumer must be told these compose, or it will read "
        "occupancy alone as visibility")
    pep = PRIMVARS_BY_NAME["bio:cell:peptide"].description
    assert "empty" in pep.lower() and "measurement" in pep.lower(), (
        "the empty-token semantics are the thing most likely to be got "
        "wrong, so they belong in the normative description")


# ── the round trip ────────────────────────────────────────────────────

def test_the_carriers_and_only_the_carriers_name_the_peptide(written):
    tokens = [str(t) for t in written.table.primvars["bio:cell:peptide"]]
    assert tokens == [TIGHT, TIGHT, "", ""], tokens


def test_occupancy_follows_the_affinity(written):
    occ = [float(v) for v in
           written.table.primvars["bio:cell:peptideOccupancy"]]
    assert occ[0] == pytest.approx(occupancy_from_ic50(TIGHT_NM), abs=1e-6)
    assert occ[1] == pytest.approx(occupancy_from_ic50(LOOSE_NM), abs=1e-6)
    # The tight binder saturates at the strong-binder cut; the loose one
    # does not. Claim first, numbers beside it.
    assert occ[0] == pytest.approx(1.0, abs=1e-6)
    assert 0.1 < occ[1] < 0.3, occ[1]
    assert occ[0] > occ[1] * 4, "39.7x in affinity must show up here"
    assert occ[2] == 0.0 and occ[3] == 0.0


def test_a_viewer_can_compute_what_a_t_cell_sees(written):
    """The composition the pair exists for."""
    mhc1 = np.array([float(v) for v in
                     written.table.primvars["bio:cell:mhc1"]])
    occ = np.array([float(v) for v in
                    written.table.primvars["bio:cell:peptideOccupancy"]])
    visible = mhc1 * occ
    # Both carriers have identical surface class I, so any difference
    # between them is the peptide and nothing else.
    assert mhc1[0] == mhc1[1]
    assert visible[0] > visible[1] > 0.0
    assert visible[2] == 0.0 and visible[3] == 0.0


def test_the_stage_still_conforms(written):
    assert written.report.ok, written.report.describe()
    codes = set(written.report.codes)
    assert not {c for c in codes if c.startswith("primvar.type")}
    assert "primvar.length" not in codes


def test_the_primvars_are_varying_and_typed_as_declared(written):
    for name in ("bio:cell:peptide", "bio:cell:peptideOccupancy"):
        assert written.table.interpolation[name] == "varying", (
            f"{name} must be per instance")
        declared = PRIMVARS_BY_NAME[name].usd_type
        authored = written.table.type_names[name]
        assert declared.replace("[]", "") in authored.lower().replace(
            "array", ""), (name, declared, authored)


# ── absent is not empty ───────────────────────────────────────────────

def test_naming_no_peptide_authors_nothing(written):
    """An unasked question must not be answered with zeros.

    Authoring a column of empty tokens would assert that no cell in the
    tissue presents anything, which is a claim about the biology rather
    than a statement that nobody asked.
    """
    with tempfile.TemporaryDirectory() as d:
        path, result = _write(d, _cells())        # no peptide=
        info = biousd.read_stage(path)
        present = [k for k in info.populations[0].primvars
                   if "peptide" in k]
        assert present == [], present
        assert "bio:cell:peptide" in result.state_absent
        assert "bio:cell:peptideOccupancy" in result.state_absent
        assert biousd.validate(path).ok


def test_an_absent_column_and_an_empty_token_are_different(written):
    """Both states exist and the reader can tell them apart."""
    with tempfile.TemporaryDirectory() as d:
        bare, _ = _write(d, _cells())
        bare_table = biousd.read_stage(bare).populations[0]
    # named: the column exists and holds measured emptiness for cell 2
    named_tokens = [str(t) for t in
                    written.table.primvars["bio:cell:peptide"]]
    assert named_tokens[2] == "", "a non-carrier is a measured zero"
    assert "bio:cell:peptide" in written.table.primvars
    # unnamed: the column does not exist at all
    assert "bio:cell:peptide" not in bare_table.primvars


def test_a_peptide_no_cell_displays_is_all_empty(written):
    """Asking about an absent neoantigen is answered, not refused.

    Every token empty and every occupancy zero is the correct answer to
    "where is this peptide?" when the answer is "nowhere" -- and it is
    visibly different from not asking.
    """
    with tempfile.TemporaryDirectory() as d:
        path, _ = _write(d, _cells(), peptide="WWWWWWWWW")
        table = biousd.read_stage(path).populations[0]
        assert [str(t) for t in table.primvars["bio:cell:peptide"]] == [""] * 4
        assert [float(v) for v in
                table.primvars["bio:cell:peptideOccupancy"]] == [0.0] * 4
        assert biousd.validate(path).ok


# ── the resolver's own edges ──────────────────────────────────────────

def test_the_peptide_is_matched_case_and_space_insensitively():
    from cognisom.biousd.usd_writer import _resolved_peptide_occupancy
    cell = NS(mhc1_displayed_peptides=[_pres(TIGHT, TIGHT_NM)])
    for probe in (TIGHT.lower(), f"  {TIGHT}  ", TIGHT.title()):
        token, occ = _resolved_peptide_occupancy(cell, probe)
        assert token == TIGHT and occ > 0.0, probe


def test_a_presentation_without_an_affinity_is_not_read_as_weak():
    """occupancy_from_ic50(None) is 1.0 by contract; honour it here too,
    rather than letting a missing prediction look like a non-binder."""
    from cognisom.biousd.usd_writer import _resolved_peptide_occupancy
    cell = NS(mhc1_displayed_peptides=[_pres(TIGHT, None)])
    token, occ = _resolved_peptide_occupancy(cell, TIGHT)
    assert token == TIGHT
    assert occ == pytest.approx(1.0)


def test_a_plain_string_presentation_also_resolves():
    """The dashboard and anything via JSON carry the sequence flat."""
    from cognisom.biousd.usd_writer import _resolved_peptide_occupancy
    cell = NS(mhc1_displayed_peptides=[NS(peptide=TIGHT, ic50_nm=TIGHT_NM)])
    token, occ = _resolved_peptide_occupancy(cell, TIGHT)
    assert token == TIGHT and occ == pytest.approx(1.0)


def test_a_cell_with_no_presentation_list_does_not_raise():
    from cognisom.biousd.usd_writer import _resolved_peptide_occupancy
    assert _resolved_peptide_occupancy(NS(), TIGHT) == ("", 0.0)
    assert _resolved_peptide_occupancy(
        NS(mhc1_displayed_peptides=None), TIGHT) == ("", 0.0)


def test_occupancy_is_clamped_into_the_unit_interval():
    """It is a share of bio:cell:mhc1, so above 1.0 is meaningless."""
    cells = [NS(position=(0, 0, 0), cell_type="cancer", cell_id=0,
                scale_um=10.0, peptide=TIGHT, peptide_occupancy=4.0),
             NS(position=(10, 0, 0), cell_type="cancer", cell_id=1,
                scale_um=10.0, peptide=TIGHT, peptide_occupancy=-2.0)]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "clamped.usda")
        biousd.write_cells(path, cells)
        table = biousd.read_stage(path).populations[0]
        occ = [float(v) for v in
               table.primvars["bio:cell:peptideOccupancy"]]
        assert occ == [1.0, 0.0], occ


def test_the_reference_writer_keeps_an_empty_token_rather_than_dropping_the_column():
    """The standard writer's own path, not Cognisom's bridge.

    ``make_examples`` -- and any engine outside Cognisom -- authors the
    pair as plain fields on a dict, where the only thing separating
    "presents none of it" from "presentation unmodelled" is an ``is not
    None`` test. A truthiness test there drops BOTH primvars for the
    WHOLE population the moment one cell is a non-carrier, which is
    every realistic stage: a subclonal variant is the normal case, and
    it is precisely the carriers-against-the-rest picture that gets
    thrown away.
    """
    carriers = [dict(position=(i * 11.0, 0.0, 0.0), cell_id=i,
                     cell_type="cancer", scale_um=10.0,
                     peptide=TIGHT if i < 2 else "",
                     peptide_occupancy=0.8 if i < 2 else 0.0)
                for i in range(4)]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "subclonal.usda")
        biousd.write_cells(path, carriers)
        table = biousd.read_stage(path).populations[0]
        assert "bio:cell:peptide" in table.primvars, (
            "a non-carrier in the population dropped the whole column")
        assert [str(v) for v in table.primvars["bio:cell:peptide"]] == [
            TIGHT, TIGHT, "", ""]
        assert [round(float(v), 3) for v in
                table.primvars["bio:cell:peptideOccupancy"]] == [
                    0.8, 0.8, 0.0, 0.0]

    # The other side of the same distinction: say nothing about
    # presentation and the columns are genuinely absent.
    silent = [{k: v for k, v in c.items()
               if k not in ("peptide", "peptide_occupancy")}
              for c in carriers]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "unmodelled.usda")
        biousd.write_cells(path, silent)
        table = biousd.read_stage(path).populations[0]
        assert "bio:cell:peptide" not in table.primvars
        assert "bio:cell:peptideOccupancy" not in table.primvars
