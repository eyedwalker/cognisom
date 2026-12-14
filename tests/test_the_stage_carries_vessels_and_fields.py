"""Bio-USD 0.4.0: the vasculature and sampled-field carriers.

Adding a carrier to a published standard is not like adding a primvar.
These tests are built around the five ways it can go wrong quietly --
every one of which produces a file that still opens, still validates
against a careless reader, and is wrong.

**Interpolation.** Per-vessel primvars are ``uniform``: one value per
curve. The cell carrier's are all ``varying``. Author a vessel primvar
``varying`` and USD does not complain; a reader without the plugin sees
``constant`` and a renderer paints every vessel with the first one's
values. So a wrong interpolation is an ERROR here, not a warning.

**Index order.** ``bio:field:values`` is x-fastest. numpy's own ravel of
an ``(nx, ny, nz)`` array is z-fastest. Read a grid with the wrong one
and you do not get an exception, you get a gradient pointing the wrong
way.

**Origin.** ``bio:field:origin`` is the CENTRE of voxel (0,0,0). The
engine indexes by ``floor(position / resolution)``, so its first voxel's
centre is at half a resolution. Half a voxel of silent offset.

**Units.** A vessel lumen and a cell both carry oxygen in mmHg, while
the engine's own field is normalised so 0.21 is arterial. The engine
attribute is called ``oxygen`` and so is the primvar, so duck-typing
gives a 476x error that looks like a collapsed vessel.

**Topology.** ``curveVertexCounts`` that disagrees with ``points`` makes
a renderer read past the end of the point array.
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

import cognisom.biousd.standard as biousd
from cognisom.biousd.standard.vocabulary import (
    CAPABILITY_FIELDS, CAPABILITY_VASCULATURE, FIELD_ATTRS, FIELD_UNITS,
    REQUIRED_FIELD_ATTRS, REQUIRED_VESSEL_PRIMVARS, VERSION,
    VESSEL_API_SCHEMA, VESSEL_PRIMVARS, VESSEL_TYPES)

MMHG_PER_FIELD_UNIT = 100.0 / 0.21


def _vessel(i=0, **kw):
    rec = dict(id=i, type="capillary",
               start=(float(i) * 300.0, 0.0, 0.0),
               end=(float(i) * 300.0, 600.0, 0.0),
               oxygen=95.0, flow=0.6, exchange_radius=50.0, diameter=8.0)
    rec.update(kw)
    return rec


def _grid(nx=6, ny=4, nz=3):
    """A grid whose value encodes its own index, so a transpose shows up."""
    out = np.zeros((nx, ny, nz), dtype="float32")
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                out[i, j, k] = 100.0 * i + 10.0 * j + k
    return out


def _write_field(tmp_path, name="f", grid=None, **kw):
    grid = _grid() if grid is None else grid
    spec = dict(units="mmHg", origin=(5.5, 5.5, 5.5), spacing=(11.0, 11.0, 11.0))
    spec.update(kw)
    path = str(tmp_path / f"{name}.usda")
    if os.path.exists(path):
        os.remove(path)
    return path, biousd.write_field(path, name, grid, **spec)


# ---------------------------------------------------------------------------
# The vocabulary
# ---------------------------------------------------------------------------

def test_the_vocabulary_declares_both_carriers():
    # Both carriers arrived at 0.4.0, so the vocabulary is at least that.
    # Not an equality: its sibling test pinned "0.3.0" the same way and
    # failed the gating lane on a version bump that changed nothing it
    # asserted. The claim below is the carriers' shape, not the number.
    assert tuple(int(n) for n in VERSION.split(".")) >= (0, 4, 0), VERSION
    assert REQUIRED_VESSEL_PRIMVARS == ("bio:vessel:id", "bio:vessel:type")
    assert REQUIRED_FIELD_ATTRS == tuple(a.name for a in FIELD_ATTRS), (
        "every field attribute is required: a grid missing its units, its "
        "size or its placement is not partially useful, it is unreadable")
    # Every per-vessel primvar is uniform. If one is varying the carrier
    # is inconsistent with itself and a renderer's behaviour depends on
    # which primvar it read first.
    assert {p.interpolation for p in VESSEL_PRIMVARS} == {"uniform"}
    assert "lymphatic" in VESSEL_TYPES, (
        "a cell entering a lymphatic LEAVES the tissue, which is a "
        "different event from entering a blood vessel")
    assert "atm" not in FIELD_UNITS and "mmHg" in FIELD_UNITS


def test_the_unit_set_is_closed_so_a_made_up_unit_is_refused(tmp_path):
    with pytest.raises(ValueError, match="bio:field:units"):
        _write_field(tmp_path, units="atm")
    with pytest.raises(ValueError, match="bio:field:units"):
        _write_field(tmp_path, units="normalised")


# ---------------------------------------------------------------------------
# Vasculature
# ---------------------------------------------------------------------------

def test_a_vessel_stage_conforms_and_carries_what_it_was_given(tmp_path):
    path = str(tmp_path / "v.usda")
    report = biousd.write_vessels(path, [_vessel(0), _vessel(1)])
    assert report.vessels == 2
    result = biousd.validate(path)
    assert result.ok and result.codes == [], result.describe()
    assert result.vessels == 2

    info = biousd.read_stage(path)
    (table,) = info.vasculature
    assert table.n == 2
    assert list(table["bio:vessel:id"]) == [0, 1]
    assert table["bio:vessel:oxygen"] == pytest.approx([95.0, 95.0])
    assert table["bio:vessel:flow"] == pytest.approx([0.6, 0.6])
    # Geometry, not primvars: the centreline and the lumen.
    assert table.vertex_counts == [2, 2] and len(table.points) == 4
    assert table.widths == pytest.approx([8.0] * 4)
    assert table.widths_interpolation == "vertex"


def test_every_per_vessel_primvar_is_authored_uniform(tmp_path):
    """One value per curve. A reader without the plugin sees `constant`
    when it is unauthored, so the writer must author it explicitly and
    the validator must insist -- the schema fallback is not the file."""
    from pxr import Usd, UsdGeom

    path = str(tmp_path / "u.usda")
    biousd.write_vessels(path, [_vessel(0), _vessel(1)])
    stage = Usd.Stage.Open(path)        # held: a prim does not outlive it
    prim = stage.GetPrimAtPath("/World/Vasculature")
    seen = 0
    for spec in VESSEL_PRIMVARS:
        attr = prim.GetAttribute(f"primvars:{spec.name}")
        assert attr and attr.HasAuthoredValue(), spec.name
        assert attr.HasAuthoredMetadata("interpolation"), spec.name
        assert UsdGeom.Primvar(attr).GetInterpolation() == "uniform"
        seen += 1
    assert seen == len(VESSEL_PRIMVARS)


def test_a_varying_per_vessel_primvar_is_an_error(tmp_path):
    """The mutation this file exists for. USD accepts it; we must not."""
    from pxr import Usd, UsdGeom

    path = str(tmp_path / "bad_interp.usda")
    biousd.write_vessels(path, [_vessel(0), _vessel(1)])
    stage = Usd.Stage.Open(path)
    attr = stage.GetPrimAtPath(
        "/World/Vasculature").GetAttribute("primvars:bio:vessel:oxygen")
    UsdGeom.Primvar(attr).SetInterpolation(UsdGeom.Tokens.varying)
    stage.GetRootLayer().Save()
    del stage

    result = biousd.validate(path)
    assert not result.ok
    assert "vessel.primvar" in result.codes
    assert any("uniform" in i.message for i in result.errors)


def test_a_broken_centreline_is_an_error(tmp_path):
    from pxr import Usd, UsdGeom, Vt

    path = str(tmp_path / "bad_counts.usda")
    biousd.write_vessels(path, [_vessel(0), _vessel(1)])
    stage = Usd.Stage.Open(path)
    curves = UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/Vasculature"))
    curves.GetCurveVertexCountsAttr().Set(Vt.IntArray([2, 3]))  # 5 != 4 points
    stage.GetRootLayer().Save()
    del stage

    result = biousd.validate(path)
    assert not result.ok and "vessel.counts" in result.codes


def test_a_duplicate_vessel_id_is_an_error(tmp_path):
    path = str(tmp_path / "dup.usda")
    biousd.write_vessels(path, [_vessel(0), _vessel(0)])
    result = biousd.validate(path)
    assert not result.ok and "vessel.id" in result.codes


def test_the_vessel_schema_may_not_be_applied_to_anything_else(tmp_path):
    """USD treats ``apiSchemaCanOnlyApplyTo`` as advisory and applies it
    anyway, so the validator is the only thing that can refuse."""
    from pxr import Usd, UsdGeom

    path = str(tmp_path / "misapplied.usda")
    biousd.write_vessels(path, [_vessel(0)])
    stage = Usd.Stage.Open(path)
    sphere = UsdGeom.Sphere.Define(stage, "/World/NotAVessel")
    assert sphere.GetPrim().AddAppliedSchema(VESSEL_API_SCHEMA)
    stage.GetRootLayer().Save()
    del stage

    result = biousd.validate(path)
    assert not result.ok and "vessel.type" in result.codes


def test_an_absurd_lumen_pressure_is_refused_at_the_writer(tmp_path):
    """One atmosphere of pure oxygen is 760 mmHg. Past that it is a unit
    error, and a file is harder to retract than a call."""
    with pytest.raises(ValueError, match="mmHg"):
        biousd.write_vessels(str(tmp_path / "hot.usda"),
                             [_vessel(0, oxygen=1e5)])


def test_the_writer_does_not_duck_type_an_engine_capillary(tmp_path):
    """The 476x trap, asserted.

    ``Capillary.oxygen`` is in the oxygen FIELD's units (where 0.21 is
    an arterial 100 mmHg, and a capillary carries 0.084 = 40 mmHg) and
    ``bio:vessel:oxygen`` is mmHg. Both are spelled ``oxygen``, and
    0.084 mmHg is a legal value -- an essentially collapsed vessel --
    so NOTHING downstream could catch it. The only
    defence is that the reference writer does not read a simulator's
    attribute names, and that is what this pins.
    """
    from cognisom.modules.vascular_module import Capillary
    from cognisom.modules.oxygen_scale import CAPILLARY_O2_LEVEL

    cap = Capillary(capillary_id=3, start=np.array([0.0, 0.0, 0.0]),
                    end=np.array([0.0, 600.0, 0.0]))
    # The precondition, read from the owner rather than copied -- a
    # local 0.21 here was asserting the SCALE ANCHOR where what the
    # writer receives is a VESSEL BOUNDARY. They stopped being the same
    # number on 2026-12-13.
    assert cap.oxygen == pytest.approx(CAPILLARY_O2_LEVEL), (
        "precondition: a capillary carries the capillary level, 40 mmHg")

    # Refused by SHAPE. Name-based filtering could not work: `oxygen`
    # and `exchange_radius` are spelled the same on both, so the first
    # attempt at this fix still authored 0.21 mmHg.
    with pytest.raises(TypeError, match="mapping"):
        biousd.write_vessels(str(tmp_path / "ducked.usda"), [cap])


def test_the_engine_adapter_is_what_converts(tmp_path):
    """And the conversion lives in exactly one named place."""
    from cognisom.biousd.usd_writer import (
        MMHG_PER_FIELD_UNIT as WRITER_FACTOR, vessels_from_capillaries)
    from cognisom.modules.vascular_module import Capillary
    from cognisom.modules.oxygen_scale import CAPILLARY_O2_LEVEL

    assert WRITER_FACTOR == pytest.approx(MMHG_PER_FIELD_UNIT)
    caps = [Capillary(capillary_id=7, start=np.array([0.0, 0.0, 0.0]),
                      end=np.array([0.0, 600.0, 0.0]))]
    (record,) = vessels_from_capillaries(caps)
    assert record["id"] == 7
    # 0.084 field units is a CAPILLARY 40 mmHg, not 0.084 mmHg. The
    # factor is the thing under test, so assert the product of the two
    # imported constants rather than a literal that has to be kept in
    # step with them by hand.
    assert record["oxygen"] == pytest.approx(
        CAPILLARY_O2_LEVEL * MMHG_PER_FIELD_UNIT), (
        "the adapter is no longer converting field units to mmHg")
    assert record["oxygen"] == pytest.approx(40.0), (
        "a capillary is no longer 40 mmHg (Tsai 2003, PMID 12843412)")
    assert record["flow"] == pytest.approx(0.5), "flow_rate is already mm/s"

    path = str(tmp_path / "converted.usda")
    biousd.write_vessels(path, vessels_from_capillaries(caps))
    (table,) = biousd.read_stage(path).vasculature
    assert table["bio:vessel:oxygen"] == pytest.approx([40.0])


# ---------------------------------------------------------------------------
# Sampled fields
# ---------------------------------------------------------------------------

def test_a_field_stage_conforms_and_round_trips_in_the_stated_order(tmp_path):
    """The index-order test, with a grid whose values encode their own
    index. A transposed read gives a different number at every voxel but
    raises nothing, so the assertion has to be on the VALUES."""
    grid = _grid()
    path, _ = _write_field(tmp_path, grid=grid)
    result = biousd.validate(path)
    assert result.ok and result.codes == [], result.describe()
    assert result.fields == 1

    (field,) = biousd.read_stage(path).fields
    assert field.name == "f" and field.units == "mmHg"
    assert field.grid_size == (6, 4, 3)
    back = field.as_array()
    assert back.shape == grid.shape
    assert np.allclose(back, grid), "the grid did not survive the round trip"
    # And the specific thing a wrong order would do: value 100*i+10*j+k.
    assert back[5, 0, 0] == pytest.approx(500.0)
    assert back[0, 3, 0] == pytest.approx(30.0)
    assert back[0, 0, 2] == pytest.approx(2.0)


def test_reading_the_flat_array_with_numpys_default_order_is_wrong(tmp_path):
    """Not a test of our code -- a test that the convention is LOAD
    BEARING, so that `as_array` stays the only place it is applied."""
    grid = _grid()
    path, _ = _write_field(tmp_path, grid=grid)
    (field,) = biousd.read_stage(path).fields
    wrong = np.asarray(field.values, dtype="float64").reshape(
        field.grid_size)                       # numpy default: C order
    assert not np.allclose(wrong, grid), (
        "if C order happened to agree, this grid cannot detect the bug "
        "the convention exists to prevent")
    assert np.allclose(field.as_array(), grid)


def test_a_values_array_that_does_not_match_the_grid_is_an_error(tmp_path):
    from pxr import Usd, Vt

    path, _ = _write_field(tmp_path)
    stage = Usd.Stage.Open(path)
    stage.GetPrimAtPath("/World/Fields/f").GetAttribute(
        "bio:field:values").Set(Vt.FloatArray([1.0, 2.0, 3.0]))
    stage.GetRootLayer().Save()
    del stage

    result = biousd.validate(path)
    assert not result.ok and "field.length" in result.codes


def test_a_zero_voxel_is_an_error(tmp_path):
    from pxr import Gf, Usd

    path, _ = _write_field(tmp_path)
    stage = Usd.Stage.Open(path)
    stage.GetPrimAtPath("/World/Fields/f").GetAttribute(
        "bio:field:spacing").Set(Gf.Vec3f(11.0, 0.0, 11.0))
    stage.GetRootLayer().Save()
    del stage

    result = biousd.validate(path)
    assert not result.ok and "field.spacing" in result.codes


def test_a_missing_required_attribute_is_an_error(tmp_path):
    from pxr import Usd

    path, _ = _write_field(tmp_path)
    stage = Usd.Stage.Open(path)
    assert stage.GetPrimAtPath("/World/Fields/f").RemoveProperty(
        "bio:field:units")
    stage.GetRootLayer().Save()
    del stage

    result = biousd.validate(path)
    assert not result.ok and "field.attr" in result.codes


def test_the_origin_is_the_centre_of_the_first_voxel_not_its_corner(tmp_path):
    """Half a voxel of silent offset, and the engine's own convention
    makes it easy to get wrong: ``SpatialField`` indexes by
    ``floor(position / resolution)``, so voxel (0,0,0) spans
    ``[0, resolution)`` and its CENTRE is at half a resolution."""
    from cognisom.biousd.usd_writer import field_for_stage
    from cognisom.modules.spatial_module import SpatialField

    sf = SpatialField("oxygen", (4, 4, 4), resolution=11.0,
                      diffusion_coeff=2000.0)
    spec = field_for_stage(sf)
    assert spec["spacing"] == pytest.approx((11.0, 11.0, 11.0))
    assert spec["origin"] == pytest.approx((5.5, 5.5, 5.5)), (
        "the engine's first voxel spans [0, 11), so its centre is 5.5")


def test_the_engine_adapter_converts_a_field_to_mmhg(tmp_path):
    from cognisom.biousd.usd_writer import field_for_stage
    from cognisom.modules.spatial_module import SpatialField

    sf = SpatialField("oxygen", (3, 3, 3), resolution=11.0,
                      diffusion_coeff=2000.0)
    sf.concentration[:] = 0.21
    spec = field_for_stage(sf)
    assert spec["units"] == "mmHg"
    assert float(np.max(spec["values"])) == pytest.approx(100.0, abs=0.01)


def test_a_field_with_no_unit_on_record_is_refused_not_guessed(tmp_path):
    """``dimensionless`` is in the closed set, so guessing would be easy
    and would attach a WRONG unit rather than no unit."""
    from cognisom.biousd.usd_writer import field_for_stage
    from cognisom.modules.spatial_module import SpatialField

    sf = SpatialField("some_new_morphogen", (2, 2, 2), 11.0, 1.0)
    with pytest.raises(ValueError, match="no unit on record"):
        field_for_stage(sf)


# ---------------------------------------------------------------------------
# All three on one stage
# ---------------------------------------------------------------------------

def test_one_stage_carries_cells_vessels_and_a_field(tmp_path):
    """Three files would leave a consumer to re-register them, which is
    the whole reason the carriers were added rather than shipped as
    sidecars."""
    cells = [dict(position=(float(i) * 11.0, 0.0, 0.0), cell_id=i,
                  cell_type="cancer", ontology_term="NCIT:C2919",
                  phase="S", age=1.0, alive=True, volume=1.0,
                  scale_um=11.0, oxygen=90.0 - i, mhc1=0.45,
                  # The optional state primvars are all fed, so the
                  # exact finding list below stays about the three
                  # carriers this test is examining.
                  peptide="YLVSCKITV", peptide_occupancy=0.8)
             for i in range(20)]
    fields = [dict(name="oxygen", values=_grid(), units="mmHg",
                   origin=(5.5, 5.5, 5.5), spacing=(11.0, 11.0, 11.0))]
    path = str(tmp_path / "all.usda")
    report = biousd.write_cells(path, cells, vessels=[_vessel(0), _vessel(1)],
                                fields=fields)
    assert (report.cells, report.vessels, report.fields) == (20, 2, ["oxygen"])

    result = biousd.validate(path)
    assert result.ok and result.codes == [], result.describe()
    assert (result.cells, result.vessels, result.fields) == (20, 2, 1)
    assert "2 vessel(s), 1 field(s)" in result.describe()

    info = biousd.read_stage(path)
    assert len(info.populations) == 1 and len(info.vasculature) == 1
    assert len(info.fields) == 1


def test_a_stage_may_carry_vessels_with_no_cells(tmp_path):
    """An angiography has no cells, and a diffusion solve has no cells.
    ``carrier.none`` used to be fatal for both."""
    for name, kwargs in (("vonly", dict(vessels=[_vessel(0)])),
                         ("fonly", dict(fields=[dict(
                             name="oxygen", values=_grid(), units="mmHg",
                             origin=(5.5, 5.5, 5.5),
                             spacing=(11.0, 11.0, 11.0))]))):
        path = str(tmp_path / f"{name}.usda")
        biousd.write_cells(path, [], **kwargs)
        result = biousd.validate(path)
        assert result.ok, result.describe()
        assert "carrier.none" not in result.codes

    # A stage with none of the three is still an error, or the check
    # would have stopped meaning anything. Built by hand, because
    # write_cells authors an (empty) carrier even for no cells, which
    # IS a population -- of zero.
    from pxr import Usd, UsdGeom

    bare = str(tmp_path / "bare.usda")
    stage = Usd.Stage.CreateNew(bare)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1e-6)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.GetRootLayer().customLayerData = {"bio:version": VERSION}
    stage.GetRootLayer().Save()
    del stage
    assert "carrier.none" in biousd.validate(bare).codes


def test_the_claims_describe_what_the_stage_actually_holds(tmp_path):
    """A claim is a statement about the file. A vessel-only stage that
    claims ``biousd.cells`` tells a consumer to expect cells it has not
    got, and the reverse leaves it unprepared for the vessels."""
    path = str(tmp_path / "claims.usda")
    biousd.write_vessels(path, [_vessel(0)])
    claims = biousd.read_stage(path).claims
    assert CAPABILITY_VASCULATURE in claims.usages
    assert claims.usages[CAPABILITY_VASCULATURE] == "hard"
    assert "biousd.cells" not in claims.usages
    assert CAPABILITY_FIELDS not in claims.usages
    assert biousd.validate(path).ok

    both = str(tmp_path / "both.usda")
    biousd.write_cells(both, [dict(position=(0.0, 0.0, 0.0), cell_id=0,
                                   cell_type="cancer", scale_um=10.0)],
                       vessels=[_vessel(0)])
    usages = biousd.read_stage(both).claims.usages
    assert {"biousd.cells", CAPABILITY_VASCULATURE} <= set(usages)


def test_a_claim_without_the_content_is_reported(tmp_path):
    """The other direction, which a writer cannot produce but a hand-
    edited or merged stage can."""
    from pxr import Usd

    path = str(tmp_path / "overclaimed.usda")
    biousd.write_cells(path, [dict(position=(0.0, 0.0, 0.0), cell_id=0,
                                   cell_type="cancer", scale_um=10.0)])
    stage = Usd.Stage.Open(path)
    prim = stage.GetDefaultPrim()
    info = dict(prim.GetCustomDataByKey("profilesInfo"))
    usages = dict(info["capabilityUsages"])
    usages[CAPABILITY_VASCULATURE] = "hard"
    info["capabilityUsages"] = usages
    prim.SetCustomDataByKey("profilesInfo", info)
    stage.GetRootLayer().Save()
    del stage

    result = biousd.validate(path)
    assert "profile.inconsistent" in result.codes
    assert any(CAPABILITY_VASCULATURE in i.message for i in result.warnings)
    # A wrong claim is a statement about the file, not a broken file.
    assert result.ok


# ---------------------------------------------------------------------------
# The published artefacts stay in step
# ---------------------------------------------------------------------------

def test_the_plugin_declares_a_schema_for_each_carrier():
    import json

    from cognisom.biousd.standard.api_schema import (
        FIELD_TF_TYPE, SCHEMA_CAPABILITIES, TF_TYPE, VESSEL_TF_TYPE)

    pkg = Path(biousd.__file__).parent
    types = json.loads((pkg / "plugin" / "plugInfo.json").read_text())[
        "Plugins"][0]["Info"]["Types"]
    for tf_name, capability in SCHEMA_CAPABILITIES.items():
        assert tf_name in types, tf_name
        assert types[tf_name]["impliesCapabilities"] == [capability]
    assert {TF_TYPE, VESSEL_TF_TYPE, FIELD_TF_TYPE} == set(SCHEMA_CAPABILITIES)

    schema = (pkg / "plugin" / "generatedSchema.usda").read_text()
    for spec in VESSEL_PRIMVARS:
        assert f"primvars:{spec.name}" in schema, spec.name
    for attr in FIELD_ATTRS:
        assert attr.name in schema, attr.name


def test_the_spec_documents_both_carriers():
    spec = (Path(biousd.__file__).parent / "SPEC.md").read_text()
    assert "## Vasculature" in spec and "## Sampled fields" in spec
    for name in (p.name for p in VESSEL_PRIMVARS):
        assert f"`{name}`" in spec, name
    for name in (a.name for a in FIELD_ATTRS):
        assert f"`{name}`" in spec, name
    # The two conventions that decide whether the data means anything
    # must be IN the spec, not only in the code.
    assert "X FASTEST" in spec
    assert "CENTRE" in spec and "corner" in spec
    assert "uniform" in spec
