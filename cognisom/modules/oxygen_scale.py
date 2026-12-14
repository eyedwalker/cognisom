"""The one place the modules engine says what an oxygen number means.

``cell.oxygen``, ``capillary.oxygen`` and the ``oxygen`` spatial field in
``cognisom/modules`` are a DIMENSIONLESS normalised level, not a partial
pressure and not a fraction of an atmosphere. This module owns the anchor
that converts it, and the two physical levels derived from that anchor
which more than one module needs.

WHY THIS FILE EXISTS
--------------------
Until 2026-12-13 the number ``0.21`` did four jobs across three modules:

1. the SCALE ANCHOR -- what "arterial" means on this axis;
2. the VESSEL BOUNDARY -- what ``capillary.oxygen`` is held at;
3. the BIRTH STATE -- ``CellState.oxygen``'s default;
4. the top of the oxygen colour ramps in the USD writers and legend.

Only (1) is correct at 0.21. (2) and (3) are physical levels a capillary
and a cell actually carry, and a capillary is not an artery. Because one
literal did all four, the engine held every vessel at 100 mmHg, started
every cell hyperoxic, and -- since ``permeability_O2`` is DERIVED from the
boundary -- had a lethal corner 134x above the level that kills. Each of
those looked locally reasonable, which is why none of them was caught.

THE OTHER ENGINE
----------------
``cognisom/core`` and ``cognisom/gpu`` carry oxygen in FRACTIONS OF AN
ATMOSPHERE, where 1 unit = 760 mmHg. The two scales differ by a factor of
1.596 and the constants of each round-trip to exact physical values only
under its own reading. Never convert an oxygen number without naming the
directory it came from. ``tests/test_the_oxygen_scales_do_not_cross.py``
pins both anchors and the factor between them.
"""

#: THE ANCHOR. The level that means arterial blood, and the mmHg it means.
#: Not a vessel boundary: ``SpatialModule`` divides its own uptake by this
#: (``q / arterial_O2``, the default secant branch) and the render ramps
#: use it as the top of the colour scale, so moving it rescales those as a
#: side effect. To model a poorly oxygenated vessel, move the BOUNDARY.
ARTERIAL_O2_LEVEL = 0.21
ARTERIAL_PO2_MMHG = 100.0

#: mmHg per unit of this scale: 476.19. Equal, by construction, to
#: ``antigen_presentation.FIELD_ARTERIAL_MMHG / FIELD_ARTERIAL``; a test
#: pins the two together so the engines cannot drift.
MMHG_PER_O2_LEVEL = ARTERIAL_PO2_MMHG / ARTERIAL_O2_LEVEL

#: THE VESSEL BOUNDARY, and the level a cell is born holding. A capillary
#: is not an artery. Tsai, Johnson & Intaglietta, "Oxygen Gradients in the
#: Microcirculation", Physiol Rev 83:933-963 (2003), PMID 12843412:
#: hamster skinfold venular capillaries at 30 +/- 9 mmHg and 52 rat
#: mesenteric capillaries spanning 17-39 mmHg, against 94.7 +/- 4.7 mmHg
#: systemic arterial IN THE SAME ANIMALS -- most of the fall happens in
#: the arterioles, upstream of the capillary. In resting skeletal muscle
#: haemoglobin is only about half-saturated by the time blood arrives.
#:
#: 40 mmHg is the TOP of that measured range, so this is the generous end
#: of the evidence, and it is the value ``cognisom/core`` already carries
#: (``tissue_config.CAPILLARY_PO2 = 40.0 / 760.0``). The two engines now
#: name the same wall in their own units.
CAPILLARY_PO2_MMHG = 40.0
CAPILLARY_O2_LEVEL = CAPILLARY_PO2_MMHG / MMHG_PER_O2_LEVEL

#: HYPOXIA, as the literature this engine is compared against defines it.
#: Movsas (PMID 11586096) and Milosevic 2012 (PMID 22465832) both report
#: HP10 -- the fraction of electrode readings below 10 mmHg -- in human
#: prostate. The threshold this replaced was 0.05 = 23.8 mmHg, which is
#: not hypoxia by any cited definition: it is 3.5x the 6.8 mmHg median
#: Milosevic measured in 247 localized prostate cancers, and close to
#: ordinary periprostatic muscle. It could only overstate hypoxia.
HYPOXIC_PO2_MMHG = 10.0
HYPOXIC_O2_LEVEL = HYPOXIC_PO2_MMHG / MMHG_PER_O2_LEVEL


def to_mmhg(level: float) -> float:
    """A level on this scale, in mmHg."""
    return float(level) * MMHG_PER_O2_LEVEL


def from_mmhg(mmhg: float) -> float:
    """A partial pressure in mmHg, on this scale."""
    return float(mmhg) / MMHG_PER_O2_LEVEL
