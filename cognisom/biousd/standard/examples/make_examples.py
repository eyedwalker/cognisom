"""Write the example files. Run from the package's parent so imports resolve:

    python -m cognisom.biousd.standard.examples.make_examples   (inside Cognisom)
    python -m biousd.examples.make_examples                     (extracted)

Each file is produced by the reference writer with a fixed seed, so they
can be regenerated and diffed. Sizes are kept under a megabyte each.
"""
from __future__ import annotations

import os
import sys

import numpy as np

try:
    from ..write import write_cells
    from ..validate import validate
except ImportError:                                # run as a plain script
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
    from standard.write import write_cells        # type: ignore
    from standard.validate import validate        # type: ignore

HERE = os.path.dirname(os.path.abspath(__file__))

#: The two peptides the engine predicted for the demo patient (SU2C
#: SC_9184_T), with the affinities it predicted, reused here so the
#: example numbers come from the shipped model rather than from
#: nowhere. Occupancy is computed, never typed in: at 12.1 nM the
#: Langmuir model saturates against its 50 nM reference and a carrier
#: reads 1.0, while at 480.3 nM the same model gives 0.19 -- which is
#: why one example carries the weak binder instead, so a consumer sees
#: a graded value somewhere in the shipped corpus.
TIGHT_PEPTIDE, TIGHT_IC50_NM = "YLVSCKITV", 12.1       # FBXL17
LOOSE_PEPTIDE, LOOSE_IC50_NM = "MLENYRNLF", 480.3      # ZNF845


def _occupancy(ic50_nm):
    """Share of MHC-I carrying the peptide, from the engine's own model."""
    try:
        from ....engine.py.immune.mhc_loading import occupancy_from_ic50
    except ImportError:                            # extracted, no engine
        p, ref = 50.0, 50.0
        theta = 1.0 / (1.0 + float(ic50_nm) / p)
        return min(1.0, theta / (1.0 / (1.0 + ref / p)))
    return float(occupancy_from_ic50(float(ic50_nm)))

#: A few identities with their ontology terms, resolved by exact label.
LINEAGES = (
    ("cancer", "NCIT:C2919", 14.0),        # prostatic adenocarcinoma cell
    ("luminal", "CL:0002340", 12.0),       # luminal cell of prostate epithelium
    ("basal", "CL:0002341", 10.0),         # basal cell of prostate epithelium
    ("fibroblast", "CL:0000057", 11.0),
    ("endothelial", "CL:0000115", 10.0),
    ("immune", "CL:0000625", 8.0),         # CD8-positive, alpha-beta T cell
    ("immune", "CL:0000623", 9.0),         # natural killer cell
    ("immune", "CL:0000235", 15.0),        # macrophage
)


#: What the slab example is a sample of, in the 0.6.0 descriptive keys.
#: Every term was resolved by exact label against EBI OLS4 on
#: 2026-12-10 rather than recalled, because a wrong CURIE here would be
#: a citation a consumer believes. There is deliberately NO
#: ``assayTerm``: these cells came from a seeded random number
#: generator, not from an assay, and the key is omitted rather than
#: filled with something plausible.
#:
#: ``tissueType`` is ``in silico`` and that is the whole reason the
#: value exists. Every file in this directory is synthetic, and until
#: 0.6.0 nothing inside them said so -- a consumer who found one had no
#: way to tell it from a measured prostate section.
SLAB_SAMPLE = {
    "bio:sample:organismTerm": "NCBITaxon:9606",          # Homo sapiens
    "bio:sample:tissueTerm": "UBERON:0002367",            # prostate gland
    "bio:sample:diseaseTerm": "MONDO:0008315",            # prostate cancer
    "bio:sample:developmentStageTerm": "HsapDv:0000087",  # human adult stage
    "bio:sample:tissueType": "in silico",
}


def _illustrative_po2(x, extent):
    """pO2 in mmHg, falling off from a vessel on the +x face.

    A plain exponential with a 150 um length scale, clamped to the
    arterial value: the point is to show the primvar carrying a real
    gradient in real units, not to model diffusion.
    """
    depth = max(0.0, float(extent) / 2.0 - float(x))
    return round(float(95.0 * np.exp(-depth / 150.0)), 2)


def _cells(rng, n, extent, lesion_fraction=0.2,
           peptide=TIGHT_PEPTIDE, ic50_nm=TIGHT_IC50_NM):
    cells = []
    n_lesion = int(n * lesion_fraction)
    occupied = _occupancy(ic50_nm)
    for i in range(n):
        if i < n_lesion:
            lineage, term, diameter = LINEAGES[0]
            position = rng.normal(0.0, extent * 0.15, 3)
        else:
            lineage, term, diameter = LINEAGES[1 + (i % (len(LINEAGES) - 1))]
            position = rng.uniform(-extent / 2, extent / 2, 3)
        cells.append(dict(
            position=tuple(float(v) for v in position), cell_id=i,
            cell_type=lineage, ontology_term=term,
            phase=("G1", "S", "G2", "M", "G0")[i % 5],
            age=float(rng.uniform(0.0, 24.0)), alive=True,
            volume=float(rng.uniform(0.85, 1.15)), scale_um=diameter,
            # The 0.3.0 state primvars, so the examples exercise them
            # rather than warn that they are absent. ILLUSTRATIVE, not
            # measured: a vessel is placed on the +x face and oxygen
            # falls off with distance from it, and surface class I is
            # held at the lineage's nominal level. The shape is
            # realistic (an mmHg gradient of tens of microns, class I
            # lower on a tumour cell); the numbers are a synthetic
            # example with a fixed seed, like the positions above.
            oxygen=_illustrative_po2(position[0], extent),
            mhc1=0.45 if lineage == "cancer" else 1.0,
            # The 0.5.0 pair. Three states appear, which is the point:
            # a lesion cell that carries the variant names the peptide
            # and reads the model's occupancy; a lesion cell that does
            # not (3 in 5 here carry it, so the clone is subclonal for
            # it, as the demo patient's are) names nothing; and no
            # other lineage can display it at all. The empty token is a
            # measurement, not a gap -- and mhc1 x occupancy is what a
            # T cell specific for this peptide actually sees, which on
            # a carrier here is 0.45 x occupancy, not 0.45.
            **(dict(peptide=peptide, peptide_occupancy=occupied)
               if lineage == "cancer" and (i % 5) < 3
               else dict(peptide="", peptide_occupancy=0.0))))
    return cells


def main() -> int:
    rng = np.random.default_rng(2026)
    made = []

    # 1. Small enough to read in a text editor: the pitch.
    path = os.path.join(HERE, "minimal_200_cells.usda")
    if os.path.exists(path): os.remove(path)
    write_cells(path, _cells(rng, 200, 120.0))
    made.append(path)

    # 2. A tissue slab, binary.
    path = os.path.join(HERE, "tissue_slab_10k_cells.usdc")
    if os.path.exists(path): os.remove(path)
    write_cells(path, _cells(rng, 10_000, 500.0), sample=SLAB_SAMPLE)
    made.append(path)

    # 3. Coloured by a per-cell field, with the ramp declared on the layer.
    cells = _cells(rng, 2_000, 240.0)
    ages = np.array([c["age"] for c in cells])
    lo, hi = float(ages.min()), float(ages.max())
    for c in cells:
        t = (c["age"] - lo) / (hi - lo)
        c["color"] = (0.93 - 0.90 * t, 0.95 - 0.76 * t, 0.98 - 0.56 * t)
    path = os.path.join(HERE, "coloured_by_age_2k_cells.usdc")
    if os.path.exists(path): os.remove(path)
    write_cells(path, cells, colour_by="bio:cell:age", colour_range=(lo, hi))
    made.append(path)

    # 4. All three carriers on one stage (0.4.0): the hypoxic cells, the
    #    two capillaries that explain them, and the oxygen field they sit
    #    in. Separate files would leave a consumer to re-register them,
    #    which is the whole reason the carriers were added.
    extent = 660.0
    cells = _cells(rng, 1_200, extent,
                   peptide=LOOSE_PEPTIDE, ic50_nm=LOOSE_IC50_NM)
    vessels = [
        dict(id=i, type="capillary",
             start=(x, -extent / 2, 0.0), end=(x, extent / 2, 0.0),
             # ILLUSTRATIVE, like the cell values: a capillary lumen is
             # 60-100 mmHg, red cells run at 0.5-1 mm/s, and the Krogh
             # radius of 50 um is the usual textbook figure.
             oxygen=95.0, flow=0.6, exchange_radius=50.0, diameter=8.0)
        for i, x in enumerate((-extent / 2, extent / 2))]
    nx, ny, nz = 12, 4, 4
    grid = np.zeros((nx, ny, nz), dtype="float32")
    for i in range(nx):
        # distance from the nearer of the two margin vessels
        x = -extent / 2 + (i + 0.5) * extent / nx
        depth = min(abs(x + extent / 2), abs(x - extent / 2))
        grid[i, :, :] = 95.0 * np.exp(-depth / 150.0)
    fields = [dict(name="oxygen", values=grid, units="mmHg",
                   origin=(-extent / 2 + extent / nx / 2,
                           -extent / 2 + extent / ny / 2,
                           -extent / 2 + extent / nz / 2),
                   spacing=(extent / nx, extent / ny, extent / nz))]
    path = os.path.join(HERE, "vessels_and_field_1k_cells.usdc")
    if os.path.exists(path): os.remove(path)
    write_cells(path, cells, vessels=vessels, fields=fields)
    made.append(path)

    worst = 0
    for path in made:
        report = validate(path)
        print(f"{os.path.basename(path):32s} {os.path.getsize(path) / 1024:7.0f} KB  "
              f"{report.describe().splitlines()[0].split(': ', 1)[1]}")
        worst = max(worst, 0 if report.ok else 1)
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
