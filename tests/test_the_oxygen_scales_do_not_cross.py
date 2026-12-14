"""This repository carries oxygen on TWO scales, and nothing used to notice.

Both are sourced and both are internally consistent. The defect is the
boundary between them, and until 2026-12-13 no test in the suite referenced an
anchor constant from both sides, so a value could cross with nothing to catch
it. One had: ``core/tissue_engine.py`` fed its own atmosphere-fraction field
to ``surface_level_from_field``, the converter that exists to translate the
OTHER engine's units.

READING A -- fractions of an atmosphere, 1 unit = 760 mmHg.
    ``cognisom/core/`` and ``cognisom/gpu/``. The discriminators round-trip to
    exact round physical numbers only at 760: ``CAPILLARY_PO2`` is 40.00 mmHg
    (Wack 2016), the oxygen field's ``uptake_km`` is 1.000 mmHg, and
    ``OXYGEN_Q_PER_HOUR`` is 8.001 mmHg/s -- matching its own docstring's
    "8.0 mmHg/s" to four figures. ``gpu/vessel_transport.py`` says so outright
    and divides by 760 at every boundary.

READING B -- a normalised level on which 0.21 IS arterial, 1 unit = 476.19
    mmHg. ``cognisom/modules/``. Its three discriminators round-trip only at
    476.19: ``ANOXIC_O2_LEVEL`` is 0.0713 mmHg (Papandreou 2005's 0.01% of a
    713 mmHg dry-gas pressure, exact), ``SpatialModule.O2_KM`` is 1.000 mmHg,
    and ``OCR_VMAX_PER_H`` is 22.100 mmHg/s -- exactly the Grimes figure the
    module cites. ``ANOXIC_O2_LEVEL`` multiplies BY 0.21 precisely because
    0.21 is that engine's anchor rather than a pressure.

So 0.21 is NOT an "inspired air" blunder in ``modules/``; it is that engine's
working anchor, and the two readings differ by exactly 760 x 0.21 / 100 =
1.596. Reading one engine's number in the other's unit is wrong in both
directions, and the direction does not announce itself: the quantity stays
bounded and stays monotone in oxygen, which is all the older tests checked.

These tests pin the PROPERTY -- each constant means the physical thing its own
comment names -- and carry the number beside it, so a re-anchoring fails here
with a reason rather than failing a dozen unrelated pins.
"""

import numpy as np
import pytest

from cognisom.core import antigen_presentation
from cognisom.core.tissue_config import CAPILLARY_PO2, TissueScaleConfig
from cognisom.gpu.vessel_transport import ARTERIAL_PO2_MMHG
from cognisom.modules.cellular_module import ANOXIC_O2_LEVEL
from cognisom.modules.spatial_module import SpatialModule

#: mmHg per unit on each scale. The B figure is not a guess: it is
#: FIELD_ARTERIAL_MMHG / FIELD_ARTERIAL, the conversion antigen_presentation
#: already performs, read as a scale rather than as a correction.
MMHG_PER_UNIT_A = antigen_presentation.MMHG_PER_ATM
MMHG_PER_UNIT_B = (antigen_presentation.FIELD_ARTERIAL_MMHG
                   / antigen_presentation.FIELD_ARTERIAL)

#: The factor by which the two disagree, and therefore the size of any
#: crossing. 760 x 0.21 / 100.
CROSSING_FACTOR = MMHG_PER_UNIT_A / MMHG_PER_UNIT_B

_CORE_ENGINE = "cognisom/core/tissue_engine.py"


def _source(rel_path):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    return (root / rel_path).read_text(encoding="utf-8")


def test_the_two_scales_differ_by_the_factor_that_gets_applied():
    """1.596, and it is the same number in both directions.

    Named so the magnitude of any crossing has one place to be read from.
    """
    assert CROSSING_FACTOR == pytest.approx(1.596, abs=1e-3)
    assert MMHG_PER_UNIT_B == pytest.approx(476.19, abs=0.01)
    # The converter's factor is exactly the reciprocal, which is why applying
    # it to a Reading-A value divides that value by 1.596.
    assert antigen_presentation.ATM_PER_FIELD_UNIT == pytest.approx(
        1.0 / CROSSING_FACTOR, rel=1e-12)
    # And the OTHER number the two get confused over: 0.21 against the core
    # field's actual boundary.
    assert 0.21 / CAPILLARY_PO2 == pytest.approx(3.99, abs=0.01)


def test_the_modules_engine_constants_only_make_sense_on_their_own_anchor():
    """Three independent constants, each naming a physical number.

    Each is read in BOTH units and only one reading reproduces the figure the
    constant's own comment cites. That is what establishes the anchor -- not
    the comment saying so.
    """
    cases = (
        ("ANOXIC_O2_LEVEL", ANOXIC_O2_LEVEL, 0.0713, "mmHg, Papandreou 0.01% of 713"),
        ("O2_KM", SpatialModule.O2_KM, 1.0, "mmHg"),
        ("OCR_VMAX_PER_H", SpatialModule.OCR_VMAX_PER_H / 3600.0,
         SpatialModule.OCR_TUMOUR_MMHG_PER_S, "mmHg/s, the cited Grimes figure"),
    )
    for name, value, cited, unit in cases:
        on_b = value * MMHG_PER_UNIT_B
        on_a = value * MMHG_PER_UNIT_A
        assert on_b == pytest.approx(cited, rel=1e-4), (
            f"{name} does not reproduce its cited {cited} {unit} on the "
            f"modules anchor; got {on_b}")
        # Not vacuous: the other reading must NOT also reproduce it, or the
        # round-trip would discriminate nothing.
        assert on_a != pytest.approx(cited, rel=1e-2), (
            f"{name} reads as {cited} {unit} under BOTH scales, so it can no "
            f"longer tell them apart")


def test_the_core_field_is_in_fractions_of_an_atmosphere():
    """40 mmHg at the vessel, 95 mmHg as the perfused ceiling, both exact."""
    assert CAPILLARY_PO2 * MMHG_PER_UNIT_A == pytest.approx(40.0, abs=1e-9)
    boundary = TissueScaleConfig.small_test().fields["oxygen"].initial_value
    assert boundary == CAPILLARY_PO2, (
        "the core oxygen field no longer starts at CAPILLARY_PO2, so the "
        "vessel boundary and the sourced capillary tension have drifted")
    # The perfused path's ceiling is the arterial inlet over an atmosphere.
    assert ARTERIAL_PO2_MMHG / MMHG_PER_UNIT_A == pytest.approx(0.125, abs=1e-9)


def test_the_core_engine_does_not_use_the_modules_converter():
    """The regression guard for the crossing that actually happened.

    ``core/tissue_engine.py``'s oxygen column is Reading A, so it must call
    ``surface_level``. It called ``surface_level_from_field`` between
    2026-12-08 and 2026-12-13, which read its own 40 mmHg vessel as 25.06
    mmHg.
    """
    src = _source(_CORE_ENGINE)
    assert "antigen_presentation.surface_level_from_field(" not in src, (
        "core/tissue_engine.py is in fractions of an atmosphere; "
        "surface_level_from_field converts FROM the modules anchor and "
        "divides this engine's oxygen by 1.596")
    # Non-vacuous: the producer must still be there. Deleting the call would
    # otherwise satisfy the assertion above.
    assert "antigen_presentation.surface_level(" in src, (
        "the MHC-I producer is gone from the core engine")


def test_the_modules_engine_still_uses_the_converter_it_needs():
    """The mirror of the above: modules/ IS Reading B, so it must convert."""
    src = _source("cognisom/modules/cellular_module.py")
    assert "hypoxic_factor_from_field" in src, (
        "cellular_module reads cell.oxygen on the 0.21 anchor and must "
        "convert before the atmosphere-fraction curve")


def test_the_wrong_converter_would_move_the_answer():
    """Proves the two guards above have teeth, and sizes the error.

    If the scales ever coincided these assertions would pass while the pins
    guarded nothing, so this fails loudly instead.
    """
    types = np.zeros(1, dtype=np.int32)
    field = np.array([CAPILLARY_PO2], dtype=np.float64)

    right = np.asarray(antigen_presentation.surface_level(field, types))
    wrong = np.asarray(antigen_presentation.surface_level_from_field(field, types))
    assert float(right[0]) != pytest.approx(float(wrong[0]), rel=1e-6), (
        "the right and wrong converters now agree, so nothing in this file "
        "can detect a crossing")
    # The wrong one is the LOWER surface level, because it understates oxygen.
    assert float(wrong[0]) < float(right[0])

    # The vessel, as each reading sees it.
    assert CAPILLARY_PO2 * MMHG_PER_UNIT_A == pytest.approx(40.0, abs=1e-9)
    misread = CAPILLARY_PO2 * antigen_presentation.ATM_PER_FIELD_UNIT * MMHG_PER_UNIT_A
    assert misread == pytest.approx(25.06, abs=0.01), (
        "the 40 mmHg vessel no longer misreads as 25.06 mmHg; the crossing "
        "factor has changed and the comments quoting it are stale")


def test_the_half_point_sits_where_the_measurement_put_it():
    """6.2 mmHg, and only on Reading A.

    This is why the live error was small in both directions: a 40 mmHg vessel
    keeps most cells far above the half-point, so a 1.596x scale error moves
    MHC-I by a few per cent, not by a factor.
    """
    half = antigen_presentation.HYPOXIC_HALF_O2
    assert half * MMHG_PER_UNIT_A == pytest.approx(6.25, abs=0.01)
    at_half = antigen_presentation.hypoxic_factor(np.array([half]))
    midpoint = (1.0 + antigen_presentation.HYPOXIC_FLOOR) / 2.0
    assert float(np.asarray(at_half)[0]) == pytest.approx(midpoint, abs=1e-9), (
        "HYPOXIC_HALF_O2 is the oxygen at which MHC-I is halfway between "
        "HYPOXIC_FLOOR and 1, not the oxygen at which the factor is 0.5")
    # A 40 mmHg vessel is 6.4 half-points up the curve, hence the small error.
    assert CAPILLARY_PO2 / half == pytest.approx(6.4, abs=0.1)


# ── an anchor is not a boundary ─────────────────────────────────────────
#
# Added 2026-12-13, with the fix it guards. Before it, ONE literal (0.21)
# was the scale anchor, the vessel boundary, the cell's birth state and
# the top of the render ramp. Each use looked locally reasonable, so
# nothing in 5,400 tests noticed that three of the four were wrong.


def test_the_anchor_and_the_vessel_boundary_are_different_numbers():
    """The structural claim: a scale is not a measurement.

    If these two are ever set equal again the engine is back to holding
    every capillary at arterial pressure, which is the state this file
    was extended to prevent.
    """
    from cognisom.modules import oxygen_scale as ox

    assert ox.ARTERIAL_O2_LEVEL != ox.CAPILLARY_O2_LEVEL, (
        "the scale anchor and the vessel boundary are the same literal "
        "again -- a capillary is being held at arterial pressure")
    assert ox.CAPILLARY_O2_LEVEL < ox.ARTERIAL_O2_LEVEL, (
        "a capillary carries MORE oxygen than an artery, which is the "
        "wrong way round")
    # Each means exactly what its source says, in mmHg.
    assert ox.to_mmhg(ox.ARTERIAL_O2_LEVEL) == pytest.approx(100.0)
    assert ox.to_mmhg(ox.CAPILLARY_O2_LEVEL) == pytest.approx(40.0)
    assert ox.to_mmhg(ox.HYPOXIC_O2_LEVEL) == pytest.approx(10.0)
    # The anchor is the one antigen_presentation agrees with, so the two
    # engines cannot drift apart silently.
    assert ox.MMHG_PER_O2_LEVEL == pytest.approx(MMHG_PER_UNIT_B)
    # ... and the boundary is the one cognisom/core already carries.
    assert ox.CAPILLARY_PO2_MMHG == pytest.approx(CAPILLARY_PO2 * 760.0), (
        "the two engines no longer name the same capillary wall")
    assert ox.to_mmhg(ox.CAPILLARY_O2_LEVEL) == pytest.approx(
        CAPILLARY_PO2 * MMHG_PER_UNIT_A), (
        "40 mmHg in modules units is no longer 40 mmHg in core units")


def test_the_lethal_corner_is_derived_from_the_threshold_that_kills():
    """permeability_O2 has no free parameter, and both inputs are live.

    It is ``q_max / (C_blood - C_death)``. Between 2026-10-26 and
    2026-12-13 BOTH inputs were stale: C_blood was the arterial anchor
    and C_death was a literal 0.02 that cellular_module had already
    retired for ANOXIC_O2_LEVEL, 134x lower. Recompute from the owners
    and compare -- that is the check a local copy cannot be.
    """
    import numpy as _np
    from cognisom.modules.cellular_module import ANOXIC_O2_LEVEL
    from cognisom.modules.oxygen_scale import CAPILLARY_O2_LEVEL
    from cognisom.modules.vascular_module import Capillary

    cap = Capillary(capillary_id=0, start=_np.zeros(3), end=_np.ones(3))
    q_max = 0.15      # cellular_module._update_metabolism, normal cell
    assert cap.permeability_O2 == pytest.approx(
        q_max / (CAPILLARY_O2_LEVEL - ANOXIC_O2_LEVEL), rel=1e-9)
    # The defining property: a cell at the tissue radius, where the Krogh
    # weight is exactly 1, sits exactly at the level that kills it. This
    # is what makes the cutoff at exchange_radius a boundary rather than
    # a cliff, and it was false by a factor of 134 until 2026-12-13.
    assert cap.conductance_weight(cap.exchange_radius) == pytest.approx(1.0)
    corner = CAPILLARY_O2_LEVEL - q_max / cap.permeability_O2
    assert corner == pytest.approx(ANOXIC_O2_LEVEL, rel=1e-9), (
        f"the lethal corner sits at {corner:.6f}, not at the anoxic "
        f"threshold {ANOXIC_O2_LEVEL:.6f}")
    # And it is not the retired number, stated explicitly so that
    # re-introducing 0.02 fails here with its own name on it.
    assert corner != pytest.approx(0.02, abs=1e-6), (
        "the lethal corner is back at the 0.02 cellular_module retired "
        "on 2026-10-26 (commit 02c2b6e)")


def test_no_module_hardcodes_a_retired_oxygen_threshold():
    """The defect class, not the instance.

    Every number this file is about went wrong the same way: a module or
    a test kept a LOCAL COPY of a threshold another module owns, and the
    copy could not notice when the owner moved. Six tests and four
    modules carried `0.05` or `0.02` as an oxygen threshold; all of them
    were green while asserting retired physics. Scan for the pattern.
    """
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "cognisom" / "modules"
    # A literal threshold compared against something oxygen-ish on the
    # same line. Deliberately narrow: this is a comparison, not a rate,
    # a fraction or a timestep.
    pattern = re.compile(
        r"(oxygen|O2|o2)\s*[<>]=?\s*0\.0[25]\b"
        r"|0\.0[25]\s*[<>]=?\s*\w*\.?(oxygen|O2|o2)\b")
    offenders = []
    for path in sorted(root.glob("*.py")):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue          # prose about the fix is allowed to name it
            if pattern.search(line):
                offenders.append(f"{path.name}:{n}: {line.strip()}")
    assert not offenders, (
        "an oxygen threshold is hardcoded again instead of imported from "
        "cognisom/modules/oxygen_scale.py or cellular_module:\n  "
        + "\n  ".join(offenders))
