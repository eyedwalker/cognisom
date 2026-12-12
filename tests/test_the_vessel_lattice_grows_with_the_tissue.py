"""A cell the vasculature cannot reach is not a cell the engine simulated.

The failure this file exists for
--------------------------------
``section_variant`` sized three things from the requested population:
the cells, the diffusion grid -- and, it turned out, not the vessels.
The cellular module overrides the section spec from
``n_normal_cells``/``n_cancer_cells`` (``cellular_module.py:1055-1058``)
and the grid is cut from the realised ``layout['domain']``, but the
vascular module reads its population out of its own ``section``
sub-dict, which carried geometry only. So the lattice stayed at
``SECTION_SPEC``'s default 1960 + 80 while the tissue grew without
bound:

======== ======== ======== =================== ========== ===========
  cells  vessels    grid    realised extent    median      past 50 um
======== ======== ======== =================== ========== ===========
   2,040       35  26x26x7    239 x 241 x  57     8.5 um         0.0%
  10,000       35  26x26x30   240 x 241 x 299    88.5 um        63.7%
 100,000       35  26x26x297  240 x 241 x 2967  1425.9 um       96.4%
======== ======== ======== =================== ========== ===========

``vascular_module.py`` skips tissue exchange entirely once a cell is
past ``exchange_radius``, so at 10,000 cells the MEDIAN cell oxygen was
0.000 -- below ``ANOXIC_O2_LEVEL`` -- and 63.3% of cells sat at exactly
zero, matching the 63.7% past-the-corner geometry. A timing measurement
taken on that configuration is a measurement of a tissue that is almost
entirely dead, which is the same shape of defect as the retired k = 1.05
scaling number: cells were cheap because they had fallen out of the
physics.

Why the obvious guard would not have caught it
-----------------------------------------------
"No live cell sits outside the diffusion grid" passes at every
population above, because the grid DOES scale. The quantity that fails
is distance to the nearest vessel, so that is what is asserted here.

Scope
-----
The lethal corner -- the distance beyond which a cell receives nothing
at all -- is asserted for every preset on every layout. The tighter
normoxic limit is asserted for every preset except Hypoxia, and on
every layout except the legacy ring:

* **Hypoxia** is sparse BY DESIGN -- a 35.9 um vessel pitch against
  Baseline's 22.0 -- and exists to put cells outside the normoxic
  limit. Measured worst case 23.5 um on section, 26.9 um on slab (4 of
  2,040 cells past the limit) and 43-45 um on ring (37-41 of 80).
  Asserting otherwise would assert the preset away.
* **ring** is legacy and draws its radial layout from an unseeded
  generator, so its order statistics move run to run.

Neither carve-out touches the corner, which is the assertion that
catches the failure above.
"""
import numpy as np
import pytest

from cognisom.dashboard.engine_runner import (
    SCENARIOS, TISSUE_LAYOUTS, EngineRunner,
)
from cognisom.modules.tissue_slab import perfusion_report


#: Presets whose whole purpose is to leave cells short of oxygen. They
#: are still held to the lethal corner, just not to the normoxic limit.
SPARSE_BY_DESIGN = frozenset({"Hypoxia"})


def _perfusion(**kwargs):
    """``(report, n_cells, n_vessels)`` for a built-but-unstepped runner."""
    runner = EngineRunner(duration=0.0, dt=0.05, **kwargs)
    runner.build()
    modules = runner.engine.modules
    positions = np.array(
        [c.position for c in modules["cellular"].cells.values()], dtype=float)
    segments = [(c.start, c.end)
                for c in modules["vascular"].capillaries.values()]
    assert len(positions) and len(segments), "nothing was built"
    return perfusion_report(positions, segments), len(positions), len(segments)


@pytest.mark.parametrize("tissue", TISSUE_LAYOUTS)
@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_no_shipped_preset_strands_a_cell_outside_its_vasculature(
        scenario, tissue):
    report, n_cells, n_vessels = _perfusion(scenario=scenario, tissue=tissue)

    assert report["n_beyond_50um"] == 0, (
        f"{scenario}/{tissue}: {report['n_beyond_50um']} of {n_cells} cells "
        f"are past the 50 um lethal corner, where the vascular module skips "
        f"exchange entirely -- worst at {report['max']:.1f} um with "
        f"{n_vessels} vessels"
    )
    if tissue != "ring" and scenario not in SPARSE_BY_DESIGN:
        assert report["n_beyond_25um"] == 0, (
            f"{scenario}/{tissue}: {report['n_beyond_25um']} of {n_cells} "
            f"cells are outside the 25 um normoxic limit, worst at "
            f"{report['max']:.1f} um"
        )


@pytest.mark.parametrize("n_cells", [10_000, 30_000])
def test_the_vessel_lattice_grows_with_the_population(n_cells):
    """The regression. A population override must be perfused too.

    Measured with the fix: 184 vessels at 10,000 cells and 541 at
    30,000, median 8.2 um and worst case under 16 um at both. Without
    it, 35 vessels at every size.
    """
    n_cancer = n_cells // 25
    report, n, n_vessels = _perfusion(
        tissue="section",
        overrides={"cellular": {"n_normal_cells": n_cells - n_cancer,
                                "n_cancer_cells": n_cancer}})

    assert n_vessels > 100, (
        f"{n_cells:,} cells got {n_vessels} vessels -- the lattice was "
        f"sized from the section spec's default population, not the run's"
    )
    assert report["n_beyond_50um"] == 0, (
        f"{report['n_beyond_50um']} of {n:,} cells past the lethal corner"
    )
    assert report["n_beyond_25um"] == 0, (
        f"{report['n_beyond_25um']} of {n:,} cells outside the normoxic "
        f"limit, worst at {report['max']:.1f} um"
    )
    # Margin against the 25 um limit, not a near miss -- the same bound
    # the slab's own perfusion test uses.
    assert report["max"] < 22.0, f"worst cell at {report['max']:.1f} um"


def test_a_bigger_population_gets_more_vessels():
    """The mechanism, stated as a monotonicity rather than a count.

    Vessel count is pinned nowhere: ``vessel_axis`` is 1, so depth adds
    vessels instead of lengthening them, and the pitch is what fixes the
    density. What must hold is that asking for 5x the cells does not
    leave the tissue on the same vasculature.
    """
    counts = []
    for n_cells in (2_000, 10_000):
        n_cancer = n_cells // 25
        _, _, n_vessels = _perfusion(
            tissue="section",
            overrides={"cellular": {"n_normal_cells": n_cells - n_cancer,
                                    "n_cancer_cells": n_cancer}})
        counts.append(n_vessels)

    assert counts[1] > counts[0] * 2, (
        f"5x the cells got {counts[1]} vessels against {counts[0]} -- the "
        f"lattice is not tracking the tissue"
    )
