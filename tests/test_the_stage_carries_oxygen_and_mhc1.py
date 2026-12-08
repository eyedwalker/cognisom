"""Bio-USD 0.3.0: ``bio:cell:oxygen`` and ``bio:cell:mhc1``.

Two primvars, and three properties that are easy to get wrong and
expensive to get wrong in a published standard:

**The unit is named and the writer converts.** The engine's oxygen field
is normalised so 0.21 is an arterial 100 mmHg; the primvar is mmHg. The
two scales differ by a factor of 476, and this repo has already shipped
a pair of oxygen scales that met without a conversion (see
``cognisom/core/antigen_presentation.py``). A stage is read by tools its
writer did not write, so a test here asserts the arriving NUMBER, not
that a number arrives.

**Absent is not zero.** Both are optional, and 0 mmHg is anoxia while
0.0 surface class I is complete immune escape -- so a writer that fills
the gap with a default publishes a dead, invisible tumour in a file that
still validates. The Workbench's ``SceneCell`` carries neither, and the
tests below pin that it comes out UNAUTHORED and reported, not zeroed.
The converse also has a test: a real measured zero must be authored.

**It is the surface level, not the gene.** Under hypoxia class I mRNA
rises while the protein is degraded, so the transcript has the wrong
sign for "what can a T cell see".
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("pxr", reason="usd-core is not importable")

from cognisom.biousd import usd_writer
from cognisom.biousd.scene_adapter import cells_from_instances
from cognisom.biousd.standard.vocabulary import (
    CELL_PRIMVARS, PRIMVARS_BY_NAME, VERSION)

#: The field's own scale, from vascular_module: 0.21 -> 100 mmHg.
MMHG_PER_FIELD_UNIT = 100.0 / 0.21


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _Cell:
    """A cell carrying whatever the test gives it, and nothing else."""

    def __init__(self, cell_id, position=(0.0, 0.0, 0.0), **state):
        self.cell_id = cell_id
        self.position = position
        self.cell_type = "cancer"
        self.phase = "G1"
        self.age = 1.0
        self.alive = True
        self.volume = 1.0
        self.scale_um = 10.0
        for key, value in state.items():
            setattr(self, key, value)


class _Nested:
    """A cell whose oxygen is where ``sync`` puts it: ``.metabolic.oxygen``."""

    class _Metabolic:
        def __init__(self, oxygen):
            self.oxygen = oxygen

    def __init__(self, cell_id, oxygen_field, mhc1):
        self.cell_id = cell_id
        self.position = (0.0, 0.0, 0.0)
        self.cell_type = "cancer"
        self.phase = "G1"
        self.age = 1.0
        self.alive = True
        self.volume = 1.0
        self.scale_um = 10.0
        self.metabolic = self._Metabolic(oxygen_field)
        self.mhc1_expression = mhc1


def _authored(tmp_path, cells, name):
    """Write ``cells`` and return (values authored for ``name`` or None, result).

    ``HasAuthoredValue`` is load-bearing: ``BioCellAPI`` is applied to
    the carrier, so every primvar in the vocabulary is DECLARED on the
    prim whether or not the writer put data there. A reader that trusts
    ``GetAttributes`` alone cannot tell an absent oxygen column from an
    anoxic one -- which is the whole point of these tests.
    """
    from pxr import Usd

    path = str(tmp_path / f"{name}.usda")
    if os.path.exists(path):
        os.remove(path)
    result = usd_writer.write_cells(path, cells)
    stage = Usd.Stage.Open(path)        # held: a prim does not outlive it
    values = None
    for prim in stage.Traverse():
        if prim.GetTypeName() != "PointInstancer":
            continue
        attr = prim.GetAttribute(f"primvars:{name}")
        if attr and attr.HasAuthoredValue():
            values = np.array(attr.Get(), dtype=float)
    return values, result


# ---------------------------------------------------------------------------
# The vocabulary
# ---------------------------------------------------------------------------

def test_the_vocabulary_declares_both_as_optional_floats():
    # These two primvars were introduced at 0.3.0, so the vocabulary must
    # be at least that -- but NOT exactly that. This line read
    # ``VERSION == "0.3.0"`` and duly failed the whole gating lane the
    # moment 0.4.0 added vessels and fields, which changed nothing this
    # test is about. The claim is "oxygen and MHC-I exist, optional, as
    # floats, with their units stated"; the version is a fact beside the
    # claim, not the claim. See the project's own rule: pin properties,
    # not measurements.
    assert tuple(int(n) for n in VERSION.split(".")) >= (0, 3, 0), VERSION
    # 9 as of 0.4.0 (2 required + 7 optional). A later version may add
    # more; it may not drop these.
    assert len(CELL_PRIMVARS) >= 9
    assert {"bio:cell:oxygen", "bio:cell:mhc1"} <= set(PRIMVARS_BY_NAME)

    o2 = PRIMVARS_BY_NAME["bio:cell:oxygen"]
    assert o2.usd_type == "float[]" and o2.minimum == 0.0
    assert o2.required is False
    assert o2.units == "mmHg", (
        "the unit must be stated in the vocabulary, not left to a "
        "convention each engine picks for itself")

    mhc1 = PRIMVARS_BY_NAME["bio:cell:mhc1"]
    assert mhc1.usd_type == "float[]" and mhc1.minimum == 0.0
    assert mhc1.required is False
    # Optional in both cases: making either required would un-conform
    # every 0.2.0 file and every engine that does not model them.
    assert {p.name for p in CELL_PRIMVARS if p.required} == {
        "bio:cell:id", "bio:cell:type"}


def test_the_mhc1_name_survives_a_name_scan():
    """``bio:cell:mhc1`` is the first primvar with a digit in its name,
    and two checked-in regexes used ``[A-Za-z]+`` and silently matched
    nothing for it. A name the project's own tooling cannot see is worse
    than a name it rejects."""
    import re
    for pattern in (r"primvar\(\"(bio:cell:[A-Za-z0-9]+)\"",
                    r"`(bio:cell:[A-Za-z0-9]+)`"):
        assert re.findall(pattern, 'primvar("bio:cell:mhc1" `bio:cell:mhc1`')


# ---------------------------------------------------------------------------
# The unit
# ---------------------------------------------------------------------------

def test_a_field_oxygen_arrives_as_the_right_number_of_mmhg(tmp_path):
    """The assertion is the VALUE. A conversion that silently did
    nothing would still produce a bounded, monotone, plausible-looking
    oxygen column."""
    wanted = np.array([0.0, 1.0, 6.25, 40.0, 100.0])
    cells = [_Cell(i, oxygen=mmhg / MMHG_PER_FIELD_UNIT, mhc1_surface=0.5)
             for i, mmhg in enumerate(wanted)]
    got, _ = _authored(tmp_path, cells, "bio:cell:oxygen")
    assert got is not None, "oxygen was not authored at all"
    assert got == pytest.approx(wanted, abs=0.01)
    # The mutation guard: without the conversion the arterial cell would
    # arrive as 0.21, which is in range for the primvar and would pass
    # any bounds check.
    assert got.max() > 50.0, (
        "an arterial cell must arrive near 100 mmHg, not as its field "
        f"value of {max(wanted) / MMHG_PER_FIELD_UNIT:.2f}")
    assert usd_writer.MMHG_PER_FIELD_UNIT == pytest.approx(100.0 / 0.21)


def test_the_conversion_cannot_make_a_negative_pressure(tmp_path):
    """The primvar's minimum is 0, and a field can carry a small
    negative from a solver's round-off. Clamped at the writer, because a
    `primvar.range` error on a published file is a worse outcome than a
    0.0."""
    cells = [_Cell(0, oxygen=-1e-9, mhc1_surface=1.0),
             _Cell(1, oxygen=0.21, mhc1_surface=1.0)]
    got, _ = _authored(tmp_path, cells, "bio:cell:oxygen")
    assert got is not None and got.min() >= 0.0


# ---------------------------------------------------------------------------
# Absent is not zero
# ---------------------------------------------------------------------------

def test_a_workbench_scene_leaves_both_unauthored_and_says_so(tmp_path):
    """``SceneCell`` has ``__slots__`` and carries no simulation state.
    If the writer defaulted the gap, every composed scene would publish
    as anoxic tissue with no class I -- a dead, invisible tumour, in a
    file that conforms."""
    scene = cells_from_instances([
        {"proto_name": "cancer_cell", "x": float(i), "y": 0.0, "z": 0.0,
         "r": 7.0} for i in range(5)])
    assert not hasattr(scene[0], "oxygen"), (
        "precondition: a SceneCell must not carry oxygen, or this test "
        "is not exercising the absent case")

    for name in ("bio:cell:oxygen", "bio:cell:mhc1"):
        got, result = _authored(tmp_path, scene, name)
        assert got is None, f"{name} must be unauthored, not defaulted"
        assert name in result.state_absent, (
            f"{name} was skipped silently; 'no oxygen column' and "
            "'anoxic tissue' look identical in a viewer")
    # And the stage still conforms: unauthored optional is a warning.
    import cognisom.biousd.standard as biousd
    path = str(tmp_path / "bio:cell:oxygen.usda")
    report = biousd.validate(path)
    assert report.ok, report.describe()
    assert "primvar.optional" in report.codes


def test_a_measured_zero_is_authored_and_not_treated_as_missing(tmp_path):
    """The other half of the same property. An anoxic, fully escaped
    cell is a RESULT, and it must survive the round trip as 0.0 rather
    than being mistaken for a cell that carries no data."""
    cells = [_Cell(i, oxygen=0.0, mhc1_surface=0.0) for i in range(4)]
    for name in ("bio:cell:oxygen", "bio:cell:mhc1"):
        got, result = _authored(tmp_path, cells, name)
        assert got is not None, f"{name} must be authored for a real zero"
        assert got == pytest.approx(np.zeros(4))
        assert name not in result.state_absent


def test_partial_coverage_is_refused_rather_than_part_filled(tmp_path):
    """A primvar needs one value per instance, so a population where
    only some cells carry oxygen cannot author it at all. Filling the
    rest with a default would invent measurements."""
    cells = [_Cell(0, oxygen=0.1, mhc1_surface=1.0),
             _Cell(1, mhc1_surface=1.0)]            # no oxygen at all
    got, result = _authored(tmp_path, cells, "bio:cell:oxygen")
    assert got is None
    assert "bio:cell:oxygen" in result.state_absent
    # mhc1 is carried by both, so it is unaffected -- the two are
    # decided independently.
    mhc1, _ = _authored(tmp_path, cells, "bio:cell:mhc1")
    assert mhc1 is not None and len(mhc1) == 2


# ---------------------------------------------------------------------------
# The two shapes that reach the writer
# ---------------------------------------------------------------------------

def test_an_engine_cell_state_reaches_the_stage(tmp_path):
    """The real simulation object, through the real hypoxia path."""
    from cognisom.modules.cellular_module import (
        CellularModule, MHC1_HYPOXIA_MEASURED)

    module = CellularModule({"n_normal_cells": 0, "n_cancer_cells": 0,
                             "mhc1_hypoxia": MHC1_HYPOXIA_MEASURED})
    cells = []
    for i, mmhg in enumerate(np.linspace(0.3, 95.0, 12)):
        cid = module.add_cell(position=np.array([i * 12.0, 0.0, 0.0]),
                              cell_type="cancer")
        cell = module.cells[cid]
        cell.oxygen = mmhg / MMHG_PER_FIELD_UNIT
        module._update_mhc1_hypoxia(cell)
        cells.append(cell)

    o2, result = _authored(tmp_path, cells, "bio:cell:oxygen")
    assert o2 is not None
    # Named, not "state_absent is empty": a later version may add an
    # optional column this test does not feed, and that must not read
    # as oxygen having gone missing.
    assert {"bio:cell:oxygen", "bio:cell:mhc1"}.isdisjoint(result.state_absent)
    assert o2.min() == pytest.approx(0.3, abs=0.05)
    assert o2.max() == pytest.approx(95.0, abs=0.05)

    mhc1, _ = _authored(tmp_path, cells, "bio:cell:mhc1")
    assert mhc1 is not None
    # The hypoxic floor at the starved end, ~unperturbed at the fed end:
    # the stage carries the gradient, not a flat column.
    from cognisom.core import antigen_presentation as ap
    assert mhc1.min() == pytest.approx(
        cells[0].mhc1_expression * ap.HYPOXIC_FLOOR, abs=0.01)
    assert mhc1.max() > mhc1.min() + 0.2


def test_a_biocell_carries_oxygen_nested_under_metabolic(tmp_path):
    """``sync`` puts engine oxygen at ``cell.metabolic.oxygen``, not at
    ``cell.oxygen``. A resolver that only looked at the top level would
    leave every synced scene without an oxygen column while the data was
    sitting one attribute away."""
    cells = [_Nested(i, oxygen_field=mmhg / MMHG_PER_FIELD_UNIT, mhc1=0.6)
             for i, mmhg in enumerate([5.0, 50.0])]
    got, result = _authored(tmp_path, cells, "bio:cell:oxygen")
    assert got is not None, "the nested shape was not reached"
    assert got == pytest.approx([5.0, 50.0], abs=0.01)
    assert {"bio:cell:oxygen", "bio:cell:mhc1"}.isdisjoint(result.state_absent)


def test_the_surface_level_wins_over_the_clonal_one(tmp_path):
    """Both attributes present and different: the stage must carry the
    surface. The transcript has the wrong SIGN under hypoxia, so this is
    not a matter of taste."""
    cells = [_Cell(i, oxygen=0.21, mhc1_expression=0.9, mhc1_surface=0.3)
             for i in range(3)]
    got, _ = _authored(tmp_path, cells, "bio:cell:mhc1")
    assert got == pytest.approx(np.full(3, 0.3))

    # With only the clonal level on the cell -- a BioImmuneCell, or any
    # caller older than the hypoxic factor -- that is the fallback.
    older = [_Cell(i, oxygen=0.21, mhc1_expression=0.9) for i in range(3)]
    got, _ = _authored(tmp_path, older, "bio:cell:mhc1")
    assert got == pytest.approx(np.full(3, 0.9))


# ---------------------------------------------------------------------------
# Round trip
# ---------------------------------------------------------------------------

def test_both_survive_a_write_and_read(tmp_path):
    import cognisom.biousd.standard as biousd

    path = str(tmp_path / "rt.usda")
    cells = [dict(position=(float(i), 0.0, 0.0), cell_id=i,
                  cell_type="cancer", ontology_term="NCIT:C2919",
                  phase="S", age=float(i), alive=True, volume=1.0,
                  scale_um=10.0, oxygen=4.0 + i, mhc1=0.4 + 0.1 * i)
             for i in range(6)]
    biousd.write_cells(path, cells)
    table = biousd.read_cells(path)
    assert "bio:cell:oxygen" in table.primvars
    assert "bio:cell:mhc1" in table.primvars
    assert list(np.round(table["bio:cell:oxygen"], 3)) == [
        pytest.approx(4.0 + i, abs=1e-3) for i in range(6)]
    assert biousd.validate(path).ok


def test_the_reference_writer_omits_them_when_unmodelled(tmp_path):
    """The standard's own writer must follow the same rule as
    cognisom's, or the convention says one thing and its reference
    implementation does another."""
    import cognisom.biousd.standard as biousd

    path = str(tmp_path / "bare.usda")
    cells = [dict(position=(float(i), 0.0, 0.0), cell_id=i,
                  cell_type="cancer", scale_um=10.0) for i in range(4)]
    report = biousd.write_cells(path, cells)
    assert "bio:cell:oxygen" not in report.primvars
    assert "bio:cell:mhc1" not in report.primvars
    assert biousd.validate(path).ok
    table = biousd.read_cells(path)
    assert "bio:cell:oxygen" not in table.primvars
