"""The minimal Bio-USD writer: cells in, a conforming stage out.

Deliberately small. It draws every cell as a unit sphere so that the
convention can be written to by anyone with ``usd-core`` and nothing
else; a tool with real morphology authors its own prototypes and sets
``protoIndices`` itself. The primvars it writes are exactly
:data:`~.vocabulary.CELL_PRIMVARS`, read from that table, so this
writer cannot author something the validator does not check.

Cells may be objects or mappings. Fields read, each defensively:
``position`` (3, um), ``cell_id``, ``cell_type``, ``ontology_term``,
``phase``, ``age``, ``alive``, ``volume``, ``scale_um`` (the diameter,
um) and optionally ``color`` (3, 0-1).

Since 0.2.0 the instancer also applies the ``BioCellAPI`` schema and the
default prim carries UsdProfiles claims, both authored as plain metadata
that needs no plugin to write (:mod:`.api_schema`, :mod:`.profiles`).
Every primvar is still authored with its type and ``varying``
interpolation explicitly, so a reader without the plugin sees exactly
the file a 0.1 writer produced plus two metadata entries it ignores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from .api_schema import apply_api, apply_field_api, apply_vessel_api
from .profiles import write_claims
from .vocabulary import (
    CELL_PHASES, CELL_PRIMVARS, CELL_TYPES, FIELD_ATTRS, FIELD_UNITS,
    METERS_PER_UNIT, SAMPLE_KEYS_BY_NAME, VERSION, VESSEL_PRIMVARS,
    VESSEL_TYPES, is_curie, sample_problem)

DEFAULT_INSTANCER = "/World/Cells"
DEFAULT_PROTOTYPE = "/Prototypes/cell"
DEFAULT_VESSELS = "/World/Vasculature"

#: An upper bound on a lumen pO2 this writer will author, mmHg. Pure
#: oxygen at one atmosphere is 760, so anything past it is a unit error.
#: There is deliberately NO matching lower guard: a vessel at 0 mmHg is
#: a collapsed or unperfused one, which is a finding a tumour model must
#: be able to state. That asymmetry is why the unit conversion lives at
#: the ENGINE boundary (see cognisom/biousd/usd_writer.write_vessels)
#: and not in a range check here -- a field-unit 0.21 passed in as mmHg
#: is numerically plausible and no guard here could catch it.
MAX_LUMEN_MMHG = 800.0
DEFAULT_FIELDS = "/World/Fields"


@dataclass
class WriteReport:
    path: str
    cells: int = 0
    primvars: List[str] = field(default_factory=list)
    #: Ontology terms that were not well-formed CURIEs and were written
    #: as empty instead, by original value.
    rejected_terms: List[str] = field(default_factory=list)
    #: ``BioCellAPI`` was applied to the instancer.
    api_applied: bool = False
    #: The prim the UsdProfiles claims were written to (the default prim).
    claims_prim: Optional[str] = None
    #: Vessels and fields authored (0.4.0).
    vessels: int = 0
    fields: List[str] = field(default_factory=list)


def _get(cell: Any, name: str, default: Any = None) -> Any:
    if isinstance(cell, dict):
        return cell.get(name, default)
    return getattr(cell, name, default)


def _token(value: Any, allowed: Sequence[str], default: str) -> str:
    text = str(getattr(value, "value", value) or default)
    return text if text in allowed else default


def sample_layer_data(sample: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """``sample`` as layer data, REFUSING anything the vocabulary rejects.

    A bad descriptive value is not clamped, defaulted or dropped the way
    an out-of-set cell token is, because the two failures are not alike.
    A wrong cell token mislabels one instance in a population a consumer
    can see; a wrong ``bio:sample:*`` value is a claim about where the
    whole file came from, it will be read as a citation, and it is in
    range by construction, so no later check can catch it. Raise here,
    at the one point where the caller still knows what it meant.
    """
    if not sample:
        return {}
    out: Dict[str, str] = {}
    for name in sorted(sample):
        problem = sample_problem(name, sample[name])
        if problem is not None:
            known = ", ".join(sorted(SAMPLE_KEYS_BY_NAME))
            raise ValueError(f"{problem}. Descriptive keys are: {known}")
        out[name] = str(sample[name])
    return out


def write_cells(path: str, cells: Iterable[Any], *,
                up_axis: str = "Y",
                instancer_path: str = DEFAULT_INSTANCER,
                prototype_path: str = DEFAULT_PROTOTYPE,
                colour_by: Optional[str] = None,
                colour_range: Optional[Sequence[float]] = None,
                vessels: Optional[Iterable[Any]] = None,
                fields: Optional[Iterable[Dict[str, Any]]] = None,
                vessels_path: str = DEFAULT_VESSELS,
                fields_path: str = DEFAULT_FIELDS,
                sample: Optional[Mapping[str, Any]] = None
                ) -> WriteReport:
    """Write ``cells`` to ``path`` as a conforming Bio-USD stage.

    ``vessels`` and ``fields`` put the 0.4.0 carriers on the SAME stage
    as the cells, which is the point of having them: a hypoxic cell and
    the capillary 300 um away from it are one picture, and three files
    would leave a consumer to re-register them. Each field is a dict of
    the keyword arguments :func:`write_field` takes -- ``name``,
    ``values``, ``units``, ``origin``, ``spacing``.

    ``sample`` is the 0.6.0 descriptive metadata: a mapping of
    ``bio:sample:*`` keys to ontology terms saying what the population
    is a sample OF. Optional, and an unknown key or a term from the
    wrong ontology raises rather than being quietly dropped.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    cells = list(cells)
    report = WriteReport(path=path, cells=len(cells))

    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, getattr(UsdGeom.Tokens, up_axis.lower()))
    UsdGeom.SetStageMetersPerUnit(stage, METERS_PER_UNIT)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    layer_data: Dict[str, Any] = {"bio:version": VERSION}
    layer_data.update(sample_layer_data(sample))
    if colour_by:
        layer_data["bio:colourBy"] = str(colour_by)
        if colour_range is not None and len(colour_range) == 2:
            layer_data["bio:colourMin"] = float(colour_range[0])
            layer_data["bio:colourMax"] = float(colour_range[1])
    stage.GetRootLayer().customLayerData = layer_data

    # A unit-diameter sphere: the instance scale is then the cell's
    # diameter in micrometres, which is what the vocabulary says.
    sphere = UsdGeom.Sphere.Define(stage, prototype_path)
    sphere.GetRadiusAttr().Set(0.5)

    instancer = UsdGeom.PointInstancer.Define(stage, instancer_path)
    instancer.GetPrototypesRel().SetTargets([sphere.GetPath()])

    n = len(cells)
    positions = np.array([tuple(float(v) for v in _get(c, "position", (0, 0, 0)))
                          for c in cells], dtype="float32").reshape(n, 3)
    diameters = np.array([float(_get(c, "scale_um", 10.0) or 10.0) for c in cells],
                         dtype="float32")
    instancer.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(positions))
    instancer.GetProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(
        np.zeros(n, dtype="int32")))
    instancer.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(
        np.repeat(diameters[:, None], 3, axis=1).astype("float32")))
    if n:
        lo = (positions - diameters[:, None] / 2).min(axis=0)
        hi = (positions + diameters[:, None] / 2).max(axis=0)
        instancer.CreateExtentAttr().Set([Gf.Vec3f(*map(float, lo)),
                                          Gf.Vec3f(*map(float, hi))])

    api = UsdGeom.PrimvarsAPI(instancer.GetPrim())
    varying = UsdGeom.Tokens.varying

    def author(name: str, type_name, values) -> None:
        pv = api.CreatePrimvar(name, type_name, varying)
        pv.Set(values)
        report.primvars.append(name)

    values_by_name: Dict[str, Any] = {}
    values_by_name["bio:cell:id"] = Vt.IntArray.FromNumpy(np.array(
        [int(_get(c, "cell_id", i) if _get(c, "cell_id", None) is not None else i)
         for i, c in enumerate(cells)], dtype="int32"))
    values_by_name["bio:cell:type"] = Vt.TokenArray(
        [_token(_get(c, "cell_type", "normal"), CELL_TYPES, "normal") for c in cells])
    terms: List[str] = []
    for c in cells:
        term = str(_get(c, "ontology_term", _get(c, "ontologyTerm", "")) or "")
        if not is_curie(term):
            report.rejected_terms.append(term)
            term = ""
        terms.append(term)
    values_by_name["bio:cell:ontologyTerm"] = Vt.TokenArray(terms)
    values_by_name["bio:cell:phase"] = Vt.TokenArray(
        [_token(_get(c, "phase", "G1"), CELL_PHASES, "G1") for c in cells])
    values_by_name["bio:cell:age"] = Vt.FloatArray.FromNumpy(np.array(
        [max(0.0, float(_get(c, "age", 0.0) or 0.0)) for c in cells], dtype="float32"))
    values_by_name["bio:cell:alive"] = Vt.BoolArray(
        [bool(_get(c, "alive", True)) for c in cells])
    values_by_name["bio:cell:volume"] = Vt.FloatArray.FromNumpy(np.array(
        [max(0.0, float(_get(c, "volume", 1.0) or 1.0)) for c in cells], dtype="float32"))

    type_names = {
        "int[]": Sdf.ValueTypeNames.IntArray,
        "token[]": Sdf.ValueTypeNames.TokenArray,
        "float[]": Sdf.ValueTypeNames.FloatArray,
        "bool[]": Sdf.ValueTypeNames.BoolArray,
    }
    # Optional state, authored only when EVERY cell carries it. A
    # primvar must have one value per instance, so partial coverage
    # cannot be authored at all; and the vocabulary forbids filling the
    # gap with a default, because 0 mmHg and 0.0 class I are
    # measurements rather than missing values.
    for name, attr in (("bio:cell:oxygen", "oxygen"),
                       ("bio:cell:mhc1", "mhc1")):
        got = [_get(c, attr, None) for c in cells]
        if cells and all(v is not None for v in got):
            values_by_name[name] = Vt.FloatArray.FromNumpy(np.array(
                [max(0.0, float(v)) for v in got], dtype="float32"))

    # Occupancy is a fraction of what bio:cell:mhc1 reports, so it is
    # clamped to [0, 1] rather than only floored: a value above 1 would
    # claim more of a peptide than the cell has class I to carry it.
    occ = [_get(c, "peptide_occupancy", None) for c in cells]
    if cells and all(v is not None for v in occ):
        values_by_name["bio:cell:peptideOccupancy"] = (
            Vt.FloatArray.FromNumpy(np.array(
                [min(1.0, max(0.0, float(v))) for v in occ],
                dtype="float32")))

    # The peptide is a free token, NOT drawn from a closed set, so it
    # does not go through _token(). The empty string is authored rather
    # than skipped: "this cell presents none of that peptide" is a
    # measurement about a cell that lacks the variant, and is exactly
    # the thing a viewer needs in order to draw the carriers apart from
    # the rest. Only an attribute that is absent on the object means
    # unmodelled -- hence the `is not None` test rather than a
    # truthiness test, which would have thrown the empty tokens away
    # and silently turned a measured zero into missing data.
    peptides = [_get(c, "peptide", None) for c in cells]
    if cells and all(p is not None for p in peptides):
        values_by_name["bio:cell:peptide"] = Vt.TokenArray(
            [str(p).strip().upper() for p in peptides])

    for primvar in CELL_PRIMVARS:
        if primvar.name not in values_by_name:
            continue            # optional and not carried; see above
        author(primvar.name, type_names[primvar.usd_type], values_by_name[primvar.name])

    colours = [_get(c, "color", None) for c in cells]
    if n and all(col is not None for col in colours):
        api.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, varying).Set(
            Vt.Vec3fArray.FromNumpy(np.array(colours, dtype="float32").reshape(n, 3)))

    # The schema is applied AFTER the primvars are authored with their
    # explicit interpolation, so a reader without the plugin sees no
    # difference; and the claims say what the stage uses: cells always,
    # ontology terms when at least one cell asserts one.
    report.api_applied = apply_api(instancer.GetPrim())

    vessels = list(vessels or ())
    if vessels:
        _author_vessels(stage, vessels, vessels_path, report)
    for spec in list(fields or ()):
        _author_field(stage, spec["name"], spec["values"],
                      units=spec["units"], origin=spec["origin"],
                      spacing=spec["spacing"], fields_path=fields_path,
                      report=report)
    # The claims describe what the stage HOLDS, so they are written
    # after the carriers rather than from the arguments.
    report.claims_prim = write_claims(
        stage, ontology=any(terms), vasculature=bool(report.vessels),
        fields=bool(report.fields))

    stage.GetRootLayer().Save()
    return report


# ── vasculature (0.4.0) ─────────────────────────────────────────────


def write_vessels(path: str, vessels: Iterable[Any], *,
                  up_axis: str = "Y",
                  curves_path: str = DEFAULT_VESSELS,
                  sample: Optional[Mapping[str, Any]] = None) -> WriteReport:
    """Write ``vessels`` to ``path`` as a conforming Bio-USD stage.

    Each vessel needs a ``start`` and an ``end`` (or a ``points``
    sequence for a polyline); everything else is optional and omitted
    when absent, on the same rule as the optional cell primvars -- a
    defaulted 0 mmHg lumen is a collapsed vessel, which is a finding,
    not a missing value.

    Attributes read, and THEIR UNITS, which this writer does not
    convert: ``id`` (int), ``type`` (a VESSEL_TYPES token), ``oxygen``
    (**mmHg**), ``flow`` (**mm/s**), ``exchange_radius`` (**um**),
    ``diameter`` (**um**). An engine whose own oxygen is normalised
    must convert before calling: ``flow_rate`` and ``capillary_id`` are
    deliberately NOT read, so passing a simulator's cell-level object
    straight in fails loudly rather than writing a 476x unit error.

    ``sample`` is the 0.6.0 descriptive metadata: a mapping of
    ``bio:sample:*`` keys to ontology terms saying what the population
    is a sample OF. Optional, and an unknown key or a term from the
    wrong ontology raises rather than being quietly dropped.
    """
    from pxr import Sdf, Usd, UsdGeom, Vt

    vessels = list(vessels)
    report = WriteReport(path=path, vessels=len(vessels))
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, getattr(UsdGeom.Tokens, up_axis.lower()))
    UsdGeom.SetStageMetersPerUnit(stage, METERS_PER_UNIT)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    layer_data: Dict[str, Any] = {"bio:version": VERSION}
    layer_data.update(sample_layer_data(sample))
    stage.GetRootLayer().customLayerData = layer_data
    if not vessels:
        stage.GetRootLayer().Save()
        return report
    _author_vessels(stage, vessels, curves_path, report)
    # cells=False: a claim is a statement about the FILE, and this one
    # holds no cells.
    report.claims_prim = write_claims(stage, cells=False, vasculature=True)
    stage.GetRootLayer().Save()
    return report


def _vessel_points(vessel: Any) -> List[Any]:
    """The centreline of one vessel, as a list of 3-tuples."""
    explicit = _get(vessel, "points", None)
    if explicit is not None:
        return [tuple(float(c) for c in p) for p in explicit]
    start, end = _get(vessel, "start", None), _get(vessel, "end", None)
    if start is None or end is None:
        raise ValueError(
            "a vessel needs either `points` or both `start` and `end`; "
            f"got start={start!r} end={end!r}")
    return [tuple(float(c) for c in start), tuple(float(c) for c in end)]


def _require_mappings(vessels: Sequence[Any]) -> None:
    """Every vessel must be a mapping, not an arbitrary object.

    This is the one place the convention is strict about SHAPE, and the
    reason is units. An object's attribute names are accidental: a
    simulator's vessel class may well have an attribute called
    ``oxygen``, carrying whatever normalisation that simulator uses --
    0.21 for "arterial" is a real example -- and ``bio:vessel:oxygen``
    is mmHg. 0.21 mmHg is a legal value (a collapsed vessel), so nothing
    downstream can catch the mistake: not the writer's range check, not
    the validator, not a reader. A dict key is something the caller
    typed on purpose; an attribute name is something their class
    happened to have.

    Cells are different and stay permissive: their primvars are
    dimensionless or in units with no competing convention, and the
    permissive reader predates this.
    """
    from collections.abc import Mapping

    for i, vessel in enumerate(vessels):
        if isinstance(vessel, Mapping):
            continue
        raise TypeError(
            f"vessel {i} is a {type(vessel).__name__}, not a mapping. "
            "write_vessels reads dict keys only, deliberately: an "
            "attribute called 'oxygen' on your own class carries your "
            "own unit, and bio:vessel:oxygen is mmHg -- a normalised "
            "value passed through would be a legal, wrong pressure that "
            "nothing downstream could detect. Convert explicitly, "
            "naming the unit as you go: "
            "{'id': ..., 'start': ..., 'end': ..., 'oxygen': <mmHg>}.")


def _author_vessels(stage, vessels, curves_path, report) -> None:
    """Author the vasculature carrier onto an open stage."""
    from pxr import Sdf, UsdGeom, Vt

    _require_mappings(vessels)

    curves = UsdGeom.BasisCurves.Define(stage, curves_path)
    # linear, and said explicitly: the default basis is cubic, which
    # would move every vessel off its own endpoints.
    curves.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
    curves.CreateWrapAttr().Set(UsdGeom.Tokens.nonperiodic)

    paths = [_vessel_points(v) for v in vessels]
    flat = [pt for path in paths for pt in path]
    curves.CreatePointsAttr().Set(Vt.Vec3fArray(flat))
    curves.CreateCurveVertexCountsAttr().Set(
        Vt.IntArray([len(path) for path in paths]))

    # widths is a DIAMETER with `vertex` interpolation: one per point,
    # so a renderer can taper a vessel and ours simply does not.
    diameters = [_get(v, "diameter", None) for v in vessels]
    if all(d is not None for d in diameters):
        widths = Vt.FloatArray([float(d) for d, path in zip(diameters, paths)
                                for _ in path])
        w = curves.CreateWidthsAttr()
        w.Set(widths)
        curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)

    api = UsdGeom.PrimvarsAPI(curves.GetPrim())
    types = {"int[]": Sdf.ValueTypeNames.IntArray,
             "token[]": Sdf.ValueTypeNames.TokenArray,
             "float[]": Sdf.ValueTypeNames.FloatArray}
    values = {
        "bio:vessel:id": Vt.IntArray(
            [int(_get(v, "id", i) if _get(v, "id", None) is not None else i)
             for i, v in enumerate(vessels)]),
        "bio:vessel:type": Vt.TokenArray(
            [_token(_get(v, "type", "capillary"), VESSEL_TYPES, "capillary")
             for v in vessels]),
    }
    for name, attr in (("bio:vessel:oxygen", "oxygen"),
                       ("bio:vessel:flow", "flow"),
                       ("bio:vessel:exchangeRadius", "exchange_radius")):
        got = [_get(v, attr, None) for v in vessels]
        if not all(g is not None for g in got):
            continue
        numbers = [max(0.0, float(g)) for g in got]
        if name == "bio:vessel:oxygen" and max(numbers) > MAX_LUMEN_MMHG:
            raise ValueError(
                f"a vessel lumen is at {max(numbers):g} mmHg, above the "
                f"{MAX_LUMEN_MMHG:g} mmHg this writer will author. "
                "bio:vessel:oxygen is in mmHg; pure oxygen at one "
                "atmosphere is 760. A value far above that is a unit "
                "error, not a measurement.")
        values[name] = Vt.FloatArray(numbers)

    for primvar in VESSEL_PRIMVARS:
        if primvar.name not in values:
            continue
        pv = api.CreatePrimvar(primvar.name, types[primvar.usd_type],
                               UsdGeom.Tokens.uniform)
        pv.Set(values[primvar.name])
        report.primvars.append(primvar.name)
    report.vessels = len(vessels)
    report.api_applied = apply_vessel_api(curves.GetPrim()) or report.api_applied


# ── sampled fields (0.4.0) ──────────────────────────────────────────


def write_field(path: str, name: str, values, *,
                units: str, origin, spacing,
                up_axis: str = "Y",
                fields_path: str = DEFAULT_FIELDS,
                sample: Optional[Mapping[str, Any]] = None) -> WriteReport:
    """Write one sampled scalar field to ``path``.

    ``values`` may be a 3-D array, in which case its shape IS the grid
    size and it is flattened X FASTEST for you -- which is the one thing
    a caller is most likely to get wrong by hand, because numpy's own
    ``ravel`` on an ``(nx, ny, nz)`` array puts z fastest.

    ``sample`` is the 0.6.0 descriptive metadata: a mapping of
    ``bio:sample:*`` keys to ontology terms saying what the population
    is a sample OF. Optional, and an unknown key or a term from the
    wrong ontology raises rather than being quietly dropped.
    """
    from pxr import Usd, UsdGeom

    report = WriteReport(path=path)
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, getattr(UsdGeom.Tokens, up_axis.lower()))
    UsdGeom.SetStageMetersPerUnit(stage, METERS_PER_UNIT)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    layer_data: Dict[str, Any] = {"bio:version": VERSION}
    layer_data.update(sample_layer_data(sample))
    stage.GetRootLayer().customLayerData = layer_data
    _author_field(stage, name, values, units=units, origin=origin,
                  spacing=spacing, fields_path=fields_path, report=report)
    report.claims_prim = write_claims(stage, cells=False, fields=True)
    stage.GetRootLayer().Save()
    return report


def _field_prim_name(name: str) -> str:
    """A legal USD prim name for a field called ``name``."""
    cleaned = "".join(c if (c.isalnum() or c == "_") else "_" for c in name)
    return cleaned if (cleaned and not cleaned[0].isdigit()) else f"f_{cleaned}"


def _author_field(stage, name, values, *, units, origin, spacing,
                  fields_path, report) -> None:
    from pxr import Gf, Sdf, UsdGeom, Vt

    if units not in FIELD_UNITS:
        raise ValueError(
            f"bio:field:units must be one of {FIELD_UNITS}, not {units!r}. "
            "The set is closed on purpose: an unchecked unit string is how "
            "a normalised 0-1 oxygen gets read as atmospheres.")
    array = np.asarray(values)
    if array.ndim == 3:
        grid = tuple(int(n) for n in array.shape)
        # order="F" on an (nx, ny, nz) array is X FASTEST, which is what
        # the vocabulary states. numpy's default C order is z fastest.
        flat = array.ravel(order="F")
    else:
        raise ValueError(
            "pass a 3-D array so its shape can be the grid size; a flat "
            "array cannot say what its index order was")

    UsdGeom.Scope.Define(stage, fields_path)
    prim_path = f"{fields_path}/{_field_prim_name(name)}"
    scope = UsdGeom.Scope.Define(stage, prim_path)
    prim = scope.GetPrim()

    def attr(attr_name, type_name, value):
        prim.CreateAttribute(attr_name, type_name, custom=False).Set(value)

    attr("bio:field:name", Sdf.ValueTypeNames.Token, str(name))
    attr("bio:field:units", Sdf.ValueTypeNames.Token, str(units))
    attr("bio:field:gridSize", Sdf.ValueTypeNames.Int3, Gf.Vec3i(*grid))
    attr("bio:field:origin", Sdf.ValueTypeNames.Float3,
         Gf.Vec3f(*(float(c) for c in origin)))
    attr("bio:field:spacing", Sdf.ValueTypeNames.Float3,
         Gf.Vec3f(*(float(c) for c in spacing)))
    attr("bio:field:values", Sdf.ValueTypeNames.FloatArray,
         Vt.FloatArray.FromNumpy(np.ascontiguousarray(flat, dtype="float32")))
    apply_field_api(prim)
    report.fields.append(str(name))
