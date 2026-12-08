"""Draw what a T cell can see, from one seeded run of the demo patient.

WHAT THIS PRODUCES, AND WHY IT IS A SCRIPT RATHER THAN A PAGE. Two
figures that answer a target-selection question for a real patient's
neoantigens:

    what_a_t_cell_sees.png    one tumour, two candidate targets, every
                              cell coloured by the share of its surface
                              class I carrying that peptide
    candidate_targets.png     every peptide the tumour displays, ranked
                              by predicted affinity, against the share
                              of the tumour that displays it

They cannot be drawn on demand in the dashboard: the run needs
MHCflurry (half a gigabyte of model, and the real predictor rather than
the PWM fallback) and a couple of minutes of engine time. So they are
rendered here, committed as assets, and the seed is recorded so anyone
can reproduce them exactly.

THE FIGURES ARE DRAWN FROM THE BIO-USD STAGE, NOT FROM THE ENGINE.
``render`` writes the run out through ``biousd.usd_writer`` and then
reads it back with ``biousd.read_cells``; every value plotted comes out
of the ``.usdc`` file. That is deliberate. If a number can be drawn
from the file, a consumer outside this repository can draw it too,
which is the entire claim Bio-USD makes. A figure built from the live
simulation objects would prove nothing about the file.

WHAT IS A MODELLING CHOICE HERE. One, and it is stated on the figure:
FBXL17 D606V is made subclonal at 0.30 of founding cancer cells, so
that the tumour has carriers and non-carriers to tell apart at all. The
engine spreads a subclone evenly through the founding order -- right
about HOW MANY cells carry it, wrong about WHERE, because a real
subclone is a contiguous patch. Everything else -- the variants, the
affinities, the geometry, the oxygen, the occupancy -- is what the
shipped pipeline produces.

Run it with the MHCflurry interpreter, not ./venv, which silently falls
back to the PWM scorer:

    PYTHONPATH=. $HOME/.venvs/mhcflurry/bin/python \\
        scripts/render_target_figures.py --out cognisom/dashboard/assets
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Any, Dict, List

import numpy as np

#: Fixed so the committed assets can be reproduced. The engine draws
#: from the shared global NumPy stream (see core/checkpoint.py), so
#: seeding it is what makes the run repeatable -- without this, two runs
#: of the same configuration give different cell counts.
SEED = 20261208

#: The mutation made subclonal, and its share of founding cancer cells.
SUBCLONAL_LABEL = "FBXL17_D606V"
SUBCLONAL_FRACTION = 0.30

#: Simulated hours. Long enough for the tumour to divide a little, short
#: enough to re-run while iterating on a figure.
HOURS = 2.0

#: Upper end of the colour ramp, in units of mhc1 x occupancy. Fixed
#: rather than taken from the data, so the two panels share a scale and
#: the comparison between them is the thing the eye does.
VISIBLE_MAX = 0.35

INK, MUTED, SURFACE, GRID = "#1a1a1a", "#6b6b6b", "#ffffff", "#e8e8e8"
#: ACCENT marks the one peptide only part of the tumour carries, against
#: BAR for every peptide all of it carries. That is the second figure's
#: entire point, so the pair was measured rather than chosen by eye. It
#: was a green, #1f6f54, which separates from BAR by 12.8 OKLab dE x100
#: under normal vision but collapses to 6.1 under deuteranopia and 6.2
#: under protanopia -- the two commonest kinds of colour blindness, and
#: under the floor of 8. Blue against a warm hue survives both: this
#: rust is 20.5 at worst, and 25.2 against the band behind it.
BAR, ACCENT, FAINT = "#4a5c8a", "#a8431f", "#c9cfdd"
NONE_GREY, TISSUE = "#c6c6c6", "#eeeeee"
STRONG_NM = 50.0           # the conventional strong-binder line

#: The occupancy ramp is SEQUENTIAL -- it encodes a magnitude -- so it
#: is one hue, light to dark. It was YlGnBu, which runs yellow to green
#: to navy: a reader cannot say whether two marks differ in amount or in
#: kind, and the one legend swatch matched neither panel, because the
#: weak binder's cells all sat in the yellow end and the strong binder's
#: in the navy end.
#:
#: Truncated rather than used whole: the bottom of Blues is paler than
#: the grey used for a cancer cell displaying NONE of the peptide, so a
#: cell displaying a little would have looked like a cell displaying
#: nothing -- the one distinction the figure exists to make.
#:
#: The floor was chosen by measurement, not by eye. The pair that must
#: separate is the lowest value actually drawn (the weak binder, 0.06 on
#: a 0.35 scale) against NONE_GREY, in OKLab dE x100 under normal vision
#: and under deuteranopia, protanopia and tritanopia:
#:
#:   floor 0.30, grey #cfcfcf -> worst  7.7 (tritanopia)   FAILS
#:   floor 0.42, grey #c6c6c6 -> worst 10.8 (tritanopia)   passes
#:
#: 8 is the separation floor. NONE_GREY vs TISSUE is 12.3 and the two
#: ends of the drawn range are 31.2 apart at worst, so raising the floor
#: did not flatten the ramp it had to stay readable as.
RAMP_NAME, RAMP_FLOOR = "Blues", 0.42


def _ramp(plt):
    """``Blues`` from RAMP_FLOOR up, as a colormap."""
    from matplotlib.colors import LinearSegmentedColormap
    base = plt.get_cmap(RAMP_NAME)
    return LinearSegmentedColormap.from_list(
        "occupancy", base(np.linspace(RAMP_FLOOR, 1.0, 256)))


def run(out_dir: str) -> Dict[str, Any]:
    """One seeded run; returns its manifest and writes a stage per target."""
    np.random.seed(SEED)

    from cognisom.biousd import usd_writer
    from cognisom.dashboard.engine_runner import EngineRunner
    from cognisom.genomics.demo_patients import load_demo_patient
    from cognisom.modules.cellular_module import MHC1_HYPOXIA_MEASURED

    patient = load_demo_patient()
    runner = EngineRunner(
        duration=HOURS, dt=0.05, tissue="section", patient=patient,
        clonal_fractions={SUBCLONAL_LABEL: SUBCLONAL_FRACTION},
        overrides={"cellular": {"mhc1_hypoxia": MHC1_HYPOXIA_MEASURED}},
    )
    runner.build()
    runner.run()

    cellular = runner.engine.modules["cellular"]
    cells = list(cellular.cells.values())
    cancer = [c for c in cells if c.cell_type == "cancer"]
    if not cancer:
        raise SystemExit("the run produced no cancer cells to draw")

    cover: Counter = Counter()
    detail: Dict[str, Dict[str, Any]] = {}
    for cell in cancer:
        shown = getattr(cell, "mhc1_displayed_peptides", None) or ()
        for presentation in shown:
            detail.setdefault(presentation.peptide.sequence, dict(
                allele=presentation.hla_allele,
                ic50_nm=round(float(presentation.ic50_nm), 1),
                gene=presentation.peptide.source_gene,
                mutation=getattr(presentation.peptide, "mutation_label", "")))
        for sequence in {p.peptide.sequence for p in shown}:
            cover[sequence] += 1
    if not cover:
        raise SystemExit(
            "no peptide reached any cell's surface. Check that the real "
            "MHCflurry predictor is on this interpreter: the PWM fallback "
            "is not what these figures are about.")

    rows = sorted((dict(peptide=s, cells=cover[s], cancer=len(cancer),
                        **detail[s]) for s in cover),
                  key=lambda r: r["ic50_nm"])

    # The two the first figure compares, picked for the contrast that
    # matters rather than by name: the tightest binder of all, against
    # the loosest one the WHOLE tumour displays.
    strong = rows[0]["peptide"]
    weak = max((r for r in rows if r["cells"] == len(cancer)),
               key=lambda r: r["ic50_nm"])["peptide"]

    manifest: Dict[str, Any] = dict(
        seed=SEED, hours=HOURS,
        patient=str(getattr(patient, "patient_id", patient)),
        cells=len(cells), cancer=len(cancer),
        hla=list(getattr(cellular, "hla_alleles", [])),
        hypoxia=cellular.mhc1_hypoxia,
        subclonal=[SUBCLONAL_LABEL, SUBCLONAL_FRACTION],
        rows=rows, stages=[])
    for tag, sequence in (("strong", strong), ("weak", weak)):
        path = os.path.join(out_dir, f"_stage_{tag}.usdc")
        result = usd_writer.write_cells(path, cells, peptide=sequence)
        if result.state_absent:
            raise SystemExit(
                f"the stage is missing {result.state_absent}; the figure "
                f"would be drawn from columns that are not there")
        manifest["stages"].append(dict(tag=tag, path=path, peptide=sequence,
                                       carriers=cover[sequence],
                                       **detail[sequence]))
    return manifest


def _panel(ax, stage, title, subtitle, Line2D, plt):
    """One target, drawn from its stage."""
    from cognisom.biousd import standard as biousd

    table = biousd.read_cells(stage["path"])
    position = np.asarray(table.positions)
    kind = np.array([str(v) for v in table["bio:cell:type"]])
    occupancy = np.array([float(v) for v in
                          table["bio:cell:peptideOccupancy"]])
    mhc1 = np.array([float(v) for v in table["bio:cell:mhc1"]])
    peptide = np.array([str(v) for v in table["bio:cell:peptide"]])
    visible = occupancy * mhc1          # what a T cell for it can see

    cancer = kind == "cancer"
    carrier = cancer & (peptide != "")

    ax.scatter(position[~cancer, 0], position[~cancer, 1], s=42, c=TISSUE,
               linewidths=0, zorder=1)
    ax.scatter(position[cancer & ~carrier, 0], position[cancer & ~carrier, 1],
               s=135, c=NONE_GREY, edgecolors=SURFACE, linewidths=1.5,
               zorder=2)
    drawn = ax.scatter(position[carrier, 0], position[carrier, 1], s=155,
                       c=visible[carrier], cmap=_ramp(plt),
                       vmin=0.0, vmax=VISIBLE_MAX, edgecolors=SURFACE,
                       linewidths=1.5, zorder=3)

    # The lesion occupies a corner of a 250 um section, so the whole
    # field would waste the picture.
    cx, cy = position[cancer, 0].mean(), position[cancer, 1].mean()
    half = max(np.ptp(position[cancer, 0]),
               np.ptp(position[cancer, 1])) / 2.0 + 22.0
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)

    ax.text(0.0, 1.085, title, transform=ax.transAxes, fontsize=13,
            color=INK, fontweight="bold", va="bottom")
    ax.text(0.0, 1.018, subtitle, transform=ax.transAxes, fontsize=9.6,
            color=MUTED, va="bottom")
    ax.set_aspect("equal")
    ax.set_xlabel("µm", fontsize=8.5, color=MUTED)
    ax.tick_params(labelsize=8, colors=MUTED, length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)

    if carrier.any():
        seen = visible[carrier]
        # A range printed as "0.06-0.06" reads as a bug rather than as a
        # tight distribution, so a range narrower than the printed
        # precision is printed as the one number it is.
        span = (f"{seen.min():.2f}" if seen.max() - seen.min() < 0.005
                else f"{seen.min():.2f}–{seen.max():.2f}")
        note = (f"{int(carrier.sum())} of {int(cancer.sum())} cancer cells "
                f"display it\na T cell for it sees {span}")
    else:
        note = "no cell displays it"
    ax.text(0.985, 0.025, note,
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8,
            color=INK, bbox=dict(boxstyle="round,pad=0.42", fc="#ffffffdd",
                                 ec=GRID, lw=0.8))
    return drawn


def draw_what_a_t_cell_sees(manifest, out_path: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.5), facecolor=SURFACE)
    fig.subplots_adjust(left=0.055, right=0.90, top=0.76, bottom=0.17,
                        wspace=0.14)
    drawn = None
    for ax, stage in zip(axes, manifest["stages"]):
        title = ("Strong binder, part of the tumour"
                 if stage["tag"] == "strong" else
                 "Weak binder, all of the tumour")
        subtitle = (f"{stage['peptide']} · {stage['ic50_nm']:.1f} nM on "
                    f"{stage['allele']} · {stage['gene']} "
                    f"{stage['mutation'].split('_', 1)[-1]}")
        drawn = _panel(ax, stage, title, subtitle, Line2D, plt)

    cax = fig.add_axes([0.915, 0.17, 0.016, 0.52])
    bar = fig.colorbar(drawn, cax=cax)
    bar.ax.tick_params(labelsize=8, colors=MUTED, length=2)
    bar.outline.set_visible(False)
    # Horizontal, above the bar: the label was two lines of rotated text
    # pressed against the figure's right edge, which is the hardest
    # thing on the page to read and says what the colour MEANS.
    cax.text(0.0, 1.045,
             "what a T cell for this\npeptide sees, per cell",
             transform=cax.transAxes, fontsize=8.6, color=INK,
             va="bottom", ha="left", linespacing=1.35)
    cax.text(0.0, -0.085,
             "bio:cell:mhc1\n× bio:cell:peptideOccupancy",
             transform=cax.transAxes, fontsize=7.6, color=MUTED,
             va="top", ha="left", family="monospace", linespacing=1.4)

    fig.text(0.055, 0.955,
             "What a T cell can see on each cell of one patient's tumour",
             fontsize=16, color=INK, fontweight="bold")
    fig.text(0.055, 0.908,
             f"SU2C {manifest['patient']} · {manifest['cells']:,} cells, "
             f"{manifest['cancer']} of them cancer · "
             f"{manifest['hours']:.0f} simulated hours · read back out of "
             "the Bio-USD stage the engine wrote",
             fontsize=10, color=MUTED)

    # Two swatches for the one blue entry, at the ramp's ends, because a
    # single mid-ramp dot matched neither panel: every cell in the weak
    # binder's panel sits near the bottom of the scale and every cell in
    # the strong binder's near the top.
    ramp = _ramp(plt)
    fig.legend(handles=[
        (Line2D([], [], marker="o", color="none", markerfacecolor=ramp(0.05),
                markeredgecolor=SURFACE, markersize=9),
         Line2D([], [], marker="o", color="none", markerfacecolor=ramp(0.95),
                markeredgecolor=SURFACE, markersize=9)),
        Line2D([], [], marker="o", color="none", markerfacecolor=NONE_GREY,
               markeredgecolor=SURFACE, markersize=9,
               label="cancer cell displaying none of it "
                     "(measured, not missing)"),
        Line2D([], [], marker="o", color="none", markerfacecolor=TISSUE,
               markeredgecolor=TISSUE, markersize=6,
               label="surrounding prostate tissue")],
        labels=["displays the peptide — shade is how much",
                "cancer cell displaying none of it (measured, not missing)",
                "surrounding prostate tissue"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.55)},
        loc="lower left", bbox_to_anchor=(0.055, 0.025), ncol=3,
        frameon=False, fontsize=9.2, labelcolor=INK, handletextpad=0.5,
        columnspacing=1.8)

    fig.text(0.055, -0.004,
             "Affinities are MHCflurry 2.1 predictions on this patient's own "
             "variants; the HLA panel is a population default, not this "
             "patient's measured typing. Carriage is "
             f"{SUBCLONAL_FRACTION:.0%} of founders by the engine's rule, "
             "which is right about HOW MANY cells carry it and wrong about "
             "WHERE — a real subclone is a contiguous patch, not a scatter. "
             "Occupancy is bounded above, not fitted.",
             fontsize=7.6, color=MUTED, va="top", wrap=True)

    fig.savefig(out_path, dpi=190, facecolor=SURFACE,
                bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return out_path


def draw_candidates(manifest, out_path: str, top: int = 15) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows: List[dict] = manifest["rows"][:top]
    fig, (axl, axr) = plt.subplots(
        1, 2, figsize=(13.6, 7.4), facecolor=SURFACE,
        gridspec_kw=dict(width_ratios=[1.45, 1.0], wspace=0.46))
    fig.subplots_adjust(left=0.135, right=0.965, top=0.73, bottom=0.13)

    y = np.arange(len(rows))[::-1]
    nm = np.array([r["ic50_nm"] for r in rows])
    coverage = np.array([r["cells"] / r["cancer"] for r in rows])
    partial = coverage < 0.999
    colours = [ACCENT if p else BAR for p in partial]

    lo, hi = float(nm.min()) * 0.55, float(nm.max()) * 1.9
    axl.axvspan(lo, STRONG_NM, color="#f2f5fa", zorder=0)
    axl.vlines(STRONG_NM, -0.8, len(rows) - 0.2, color="#b9c2d4", lw=1.3,
               zorder=1)
    axl.hlines(y, lo, nm, color=FAINT, lw=1.6, zorder=2)
    axl.scatter(nm, y, s=92, c=colours, edgecolors=SURFACE, linewidths=1.4,
                zorder=3)
    for row_y, value in zip(y, nm):
        axl.text(value * 1.07, row_y, f"{value:,.0f}", va="center",
                 fontsize=8.6, color=MUTED)
    axl.set_xscale("log")
    axl.set_xlim(lo, hi)
    axl.set_ylim(-0.8, len(rows) - 0.2)
    axl.set_yticks(y)
    axl.set_yticklabels([f"{r['peptide']}   {r['gene']} "
                         f"{r['mutation'].split('_', 1)[-1]}" for r in rows],
                        fontsize=9.3, color=INK, fontfamily="monospace")
    axl.set_xlabel("predicted IC50, nM  (lower binds tighter)", fontsize=9,
                   color=MUTED)
    axl.text(STRONG_NM * 0.96, len(rows) - 0.62,
             f"{STRONG_NM:.0f} nM — the strong-binder line", fontsize=8.4,
             color=MUTED, ha="right")
    axl.set_title("Ranked by predicted binding", fontsize=12.6, color=INK,
                  loc="left", pad=11, fontweight="bold")

    axr.barh(y, coverage, height=0.62, color=colours, zorder=3)
    for row_y, share, row in zip(y, coverage, rows):
        axr.text(share + 0.022, row_y, f"{row['cells']}/{row['cancer']}",
                 va="center", fontsize=8.6, color=MUTED)
    axr.set_xlim(0, 1.17)
    axr.set_ylim(-0.8, len(rows) - 0.2)
    axr.set_yticks([])
    axr.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axr.set_xticklabels(["0", "25%", "50%", "75%", "all"])
    axr.set_xlabel("share of the tumour's cancer cells displaying it",
                   fontsize=9, color=MUTED)
    axr.set_title("Coverage — what ranking by affinity does not show",
                  fontsize=12.6, color=INK, loc="left", pad=11,
                  fontweight="bold")

    for ax in (axl, axr):
        ax.tick_params(labelsize=8.6, colors=MUTED, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_axisbelow(True)

    fig.text(0.045, 0.945,
             "One patient's neoantigens: the tightest binder is on a "
             "quarter of the tumour", fontsize=16, color=INK,
             fontweight="bold")
    fig.text(0.045, 0.898,
             f"SU2C {manifest['patient']} · top {len(rows)} of "
             f"{len(manifest['rows'])} peptides the engine displays on "
             f"{manifest['cancer']} cancer cells · MHCflurry 2.1 on this "
             "patient's own variants", fontsize=10, color=MUTED)
    fig.text(0.045, 0.845,
             "Rust marks a peptide only part of the tumour carries. The "
             "engine's own recorded experiment found coverage, not affinity, "
             "decides the outcome — so the top of the left-hand list is not "
             "the answer to \"what should we target\".",
             fontsize=9.3, color=INK)

    fig.savefig(out_path, dpi=190, facecolor=SURFACE,
                bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="cognisom/dashboard/assets",
                        help="directory for the PNGs and the manifest")
    parser.add_argument("--keep-stages", action="store_true",
                        help="keep the intermediate .usdc stages")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    manifest = run(args.out)
    print(f"seed {manifest['seed']} · {manifest['cells']} cells, "
          f"{manifest['cancer']} cancer · {len(manifest['rows'])} candidates")
    for stage in manifest["stages"]:
        print(f"  {stage['tag']:7s} {stage['peptide']} "
              f"{stage['ic50_nm']:.1f} nM  {stage['carriers']} carriers")

    first = draw_what_a_t_cell_sees(
        manifest, os.path.join(args.out, "what_a_t_cell_sees.png"))
    second = draw_candidates(
        manifest, os.path.join(args.out, "candidate_targets.png"))

    # The manifest is the figures' provenance: it names the run that
    # produced the committed PNGs, so a reader can tell whether a figure
    # is still the one this code draws.
    recorded = {k: v for k, v in manifest.items() if k != "stages"}
    recorded["stages"] = [{k: v for k, v in s.items() if k != "path"}
                          for s in manifest["stages"]]
    manifest_path = os.path.join(args.out, "target_figures.json")
    with open(manifest_path, "w") as handle:
        json.dump(recorded, handle, indent=1, sort_keys=True)

    if not args.keep_stages:
        for stage in manifest["stages"]:
            try:
                os.remove(stage["path"])
            except OSError:
                pass

    for path in (first, second, manifest_path):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
