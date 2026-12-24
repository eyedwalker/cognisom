"""What the engine computes each step, and what each number rests on.

The single source for the public methods page (``?page=methods``), and
the companion to ``docs/simulation_methods.md``: the prose lives in the
document, the CHECKABLE parts live here.

Same discipline as ``capabilities.py``. This is data, not prose, so a
test can hold it to the repository:

* every module row names the source file that computes it, and
  ``tests/test_the_methods_page_matches_the_engine.py`` fails if a file
  is missing, or if a module an ordinary run enables has no row here;
* the signal table and the kill table are READ from
  ``modules/signalling.py`` and ``engine/py/immune/kill_calibration.py``
  rather than retyped, so a number cannot be right here and wrong there;
* the validation rows are read from ``capabilities.py``, so the methods
  page and the roadmap page cannot disagree about what has been tested;
* every limitation names what would have to change to lift it, because
  "known limitation" with no remedy is an excuse rather than a plan.

A scientist's first question is not what the model does, it is which
parts of it are load-bearing and which are decoration. The page is
ordered to answer that: what is computed, which of it changes a run,
what each number rests on, what has been tested against something
outside the model, and what is known to be wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from cognisom.provenance import ENGINE, ENGINE_ORDER, Provenance

#: Where the narrative lives. Rendered by the page; the path is checked
#: by the test, so a moved file breaks the build and not the reader.
NARRATIVE = "docs/simulation_methods.md"


# ── What the engine runs ─────────────────────────────────────────────

#: A module whose output changes what some cell does in a default run.
CHANGES = "changes a run"
#: A module that is enabled, costs time, and reports numbers that
#: nothing reads back into a cell's fate. Not a bug to hide: a reader
#: looking at a dashboard plot deserves to know which curves are inert.
REPORTS_ONLY = "reported only"
#: A module registered but off in a default run.
OFF = "off by default"

WIRING = (CHANGES, REPORTS_ONLY, OFF)

WIRING_MEANING = {
    CHANGES: "Its output is read by another module and changes what a "
             "cell does. Turning it off changes the result.",
    REPORTS_ONLY: "It runs and reports numbers, and nothing reads them "
                  "back into any cell's fate. Its plots move; the "
                  "simulation does not.",
    OFF: "Registered but not enabled in a default run.",
}


@dataclass(frozen=True)
class ModuleRow:
    """One engine module, and the file that computes it."""

    key: str            # the name the engine registers it under
    title: str          # what to call it on the page
    computes: str       # what it works out each step, in plain words
    source: str         # repository path
    wiring: str         # one of WIRING
    #: The quantity a reader is most likely to want to check, and how it
    #: is obtained. Empty where the module is plumbing.
    worked_example: str = ""
    #: What to distrust about it. Empty is a claim, so leave it empty
    #: only where there is nothing to say.
    caveat: str = ""

    def __post_init__(self) -> None:
        if self.wiring not in WIRING:
            raise ValueError(f"unknown wiring {self.wiring!r}")


#: Every module the engine can register, apart from the four solver
#: back-ends (ODE, BNGL, hybrid, Smoldyn), which are alternative
#: integrators rather than biology. The test asserts that every module
#: an ordinary run ENABLES has a row here, so a new one cannot ship
#: undescribed.
#: Kill-path provenance badges and glosses. These live here rather
#: than on the page because a test has to be able to check that every
#: status the engine emits is badged AND explained; it used to grep the
#: page's source for a quoted literal, which stopped working the moment
#: the keys were derived from the enum instead of retyped.
#:
#: Kill-path provenance vocabulary, from KillParameter. An unknown
#: status falls back to a grey badge carrying the raw word rather than
#: being dropped, so a new label shows up on the page instead of
#: silently reading as "fine".
STATUS_BADGE = {
    ENGINE[grade]: f":{colour}-badge[{label}]"
    for grade, colour, label in (
        (Provenance.MEASURED, "green", "Sourced"),
        (Provenance.DERIVED, "green", "Derived"),
        (Provenance.CALIBRATED, "orange", "Calibration choice"),
        (Provenance.ESTIMATED, "orange", "Estimate"),
        (Provenance.PLACEHOLDER, "gray", "Placeholder"),
    )
}

#: This page explains the engine's grades at length; the cell catalogue
#: gives a one-line gloss of the same five (cognisom/provenance.MEANING).
#: Two registers for two audiences is deliberate. Two independently
#: hand-written key sets was not, so these are keyed off the enum.
STATUS_MEANING = {
    ENGINE[grade]: text
    for grade, text in (
        (Provenance.MEASURED,
         "taken directly from a published measurement, with that paper's "
         "range"),
        (Provenance.DERIVED,
         "computed from sourced numbers by a stated model, not fitted"),
        (Provenance.CALIBRATED,
         "chosen so a mechanism reproduces a measured behaviour; the "
         "choice is the model's, the behaviour is not"),
        (Provenance.ESTIMATED,
         "no measurement found; a plausible value inside a stated range, "
         "labelled so it is never mistaken for one"),
        (Provenance.PLACEHOLDER, "a stand-in, pending evidence"),
    )
}


MODULES: Tuple[ModuleRow, ...] = (
    ModuleRow(
        "cellular", "Cells",
        "The cell population: division, death, state, mutations, and "
        "what a daughter inherits.",
        "cognisom/modules/cellular_module.py", CHANGES,
        "Division needs two things at once: the cell's own timer "
        "elapsed, and its circadian clock in the permissive window. "
        "Androgen-receptor signalling does not gate it -- it STRETCHES "
        "the timer. Below a dead band of 0.95 the interval is divided "
        "by the cell's SUPPRESSION fraction -- how far treatment has "
        "pushed it below its own baseline, with the cell's intrinsic AR "
        "drive divided out -- so a cell at half suppression takes twice "
        "as long to divide and one at 0.05 takes twenty times as long. "
        "Suppression rather than absolute signalling because a cell "
        "born with low AR drive is not a cell in withdrawal: keying "
        "this on the absolute level made an untreated tumour slow down "
        "merely for being varied, and made an agonist-driven resistant "
        "arm outgrow vehicle by a third. The coupling is also one-sided "
        "on purpose: above the dead band nothing speeds up, which is "
        "the measured biology. That is how androgen deprivation slows "
        "growth here without killing outright.",
        "Cell cycle is a timer with a gate, not a modelled "
        "G1/S/G2/M with checkpoints."),
    ModuleRow(
        "vascular", "Blood supply",
        "The capillary network, and how much oxygen and glucose each "
        "cell receives.",
        "cognisom/modules/vascular_module.py", CHANGES,
        "A cell's oxygen is NOT read from the diffusion field. It comes "
        "from the Krogh-cylinder steady state at that cell's distance "
        "to its nearest capillary, from a vessel treated as a finite "
        "reservoir rather than an infinite source. The field exists for "
        "the molecules that genuinely are transport-limited.",
        "At the default 22 um vessel pitch no cell is hypoxic and none "
        "sits more than ~16 um from a capillary, which is better "
        "perfused than any real tumour. The pitch is a run parameter "
        "and a sparser lattice does produce hypoxia. One shipped preset "
        "asks for one: Hypoxia runs a 35.9 um pitch, which puts its "
        "worst cell 23.5 um from a vessel on the section layout, 26.9 um "
        "on the slab and 43-45 um on the legacy ring, where 46% of "
        "cells are past the 25 um normoxic limit. See the limitations "
        "below."),
    ModuleRow(
        "spatial", "Diffusing signals",
        "The concentration fields, and which cells can sense them.",
        "cognisom/modules/spatial_module.py", CHANGES,
        "A field that equilibrates within one step is solved implicitly, "
        "by LU factorisation of the steady-state operator, and the "
        "result is REFUSED if it violates the maximum principle that "
        "operator is supposed to guarantee. Fields that do not "
        "equilibrate take explicit sub-steps under a CFL bound.",
        "Six fields are solved; three are read by anything. The signal "
        "table below says which."),
    ModuleRow(
        "immune", "Immune cells",
        "T cell, NK cell and macrophage patrol, recognition, contact "
        "and killing.",
        "cognisom/modules/immune_module.py", CHANGES,
        "Each lineage kills by a different measured rule, and the kill "
        "table below gives every number. An immune cell scans before it "
        "moves, which is what lets it find a target rather than sit "
        "beside one, and it biases its walk up the chemokine gradient.",
        "By default every T cell is treated as tumour-reactive, which "
        "is almost certainly too generous; see the limitations."),
    ModuleRow(
        "ar_signaling", "Androgen receptor and PSA",
        "Each cell's androgen-receptor pathway and its PSA output, and "
        "what a drug does to it.",
        "cognisom/modules/ar_signaling_module.py", CHANGES,
        "A stiff ODE per cell, integrated with an implicit BDF method "
        "in one batched solve per step -- explicit solvers fabricate "
        "mass on this system. A drug is resolved against THIS cell's "
        "receptor, so the same dose blocks a wild-type cell and acts as "
        "an agonist on one carrying AR F877L.",
        "Drug exposure is uniform unless a run asks for a penetration "
        "distance, and on the shipped vessel lattice even then almost "
        "every cell is well perfused."),
    ModuleRow(
        "molecular", "DNA, RNA and peptides",
        "Transcription, translation, mutation, and the peptides a "
        "cancer cell puts on MHC class I.",
        "cognisom/modules/molecular_module.py", CHANGES,
        "This is the path from the patient's VCF to a kill: a mutation "
        "changes a protein sequence, the sequence is cut into peptides, "
        "the peptides are scored against the patient's HLA alleles, and "
        "what binds is displayed for a T cell to recognise.",
        "Binding is predicted by MHCflurry where it is installed, and "
        "falls back to a position-weight matrix where it is not -- a "
        "much weaker scorer. Runs state which one they used."),
    ModuleRow(
        "circadian", "The clock",
        "Each cell's clock phase, which gates division.",
        "cognisom/modules/circadian_module.py", CHANGES,
        "Division is gated on the clock (Matsuo 2003, PMID 12934012). "
        "Only the gate is wired: the module also computes a metabolic "
        "and an immune modifier, and both are unsourced magnitudes left "
        "as documented hooks rather than switched on.",
        "The permissive window is an ESTIMATE, and it moves the "
        "baseline division count more than any other single choice "
        "here."),
    ModuleRow(
        "morphogen", "Chemokine secretion",
        "Which cells secrete the chemokine that recruits immune cells, "
        "and at what rate.",
        "cognisom/modules/morphogen_module.py", CHANGES,
        "Cancer cells are sources on the spatial module's cytokine "
        "field; immune cells read its gradient during patrol. This is "
        "the CXCL12/CXCR4 class of mechanism written with the cell "
        "types this engine has.",
        "The secretion rate is an ESTIMATE and the field is therefore "
        "dimensionless -- no usable per-cell CXCL12 rate was found. "
        "What the consumer uses is the gradient's shape, not its "
        "units."),
    ModuleRow(
        "lymphatic", "Lymphatics",
        "Lymphatic vessels, intravasation, and a metastasis counter.",
        "cognisom/modules/lymphatic_module.py", CHANGES,
        "A cancer cell that meets a lymphatic can leave the tissue. "
        "MEASURED 2026-12-24 on the SLAB layout with the tumour at 74% "
        "of the tissue, over 48 h, seed 11, the shipped module set, "
        "PWM scorer: the sink removes 14 cells untreated and 6 under "
        "enzalutamide, against 2,267 and 223 deaths in those same two "
        "arms -- a real sink, and a small one. The configuration is "
        "named because it decides the answer: the sink only fires "
        "where the vessel ring crosses the tumour margin, and on the "
        "default SECTION layout it removes nobody at all. Adding the "
        "tumour's own turnover (CANCER_CELL_LOSS_FACTOR) both shrank "
        "the sink and enlarged what it is compared against -- "
        "untreated departures fell 26 to 14 along with the tumour "
        "itself (5,205 cancer cells to 1,712) while deaths rose 268 "
        "to 2,267. The enzalutamide arm is unmoved to the digit, "
        "because a suppressed tumour does not divide and the loss "
        "hazard scales by the REALIZED birth rate.",
        "Both of its rates are ESTIMATES, and the metastasis counter is "
        "a mechanism demonstration, not a prediction. Do not read "
        "'Metastasis Risk' as a risk."),
    ModuleRow(
        "epigenetic", "Methylation and histone marks",
        "Per-cell methylation and histone state for five genes, "
        "inherited at division.",
        "cognisom/modules/epigenetic_module.py", REPORTS_ONLY,
        "",
        "MEASURED, 2026-11-13: it tracks ~2,000 cells, costs about 2.5% "
        "of every engine step and takes ~31,000 random draws per step "
        "(~104 million over a week-long run), and "
        "get_expression_modifier() -- the one function by which "
        "methylation could change transcription -- has no caller "
        "anywhere outside this module. The 'Avg Methylation' and "
        "'Silenced Genes' curves on the Simulation page move; no cell's "
        "fate depends on them."),
    ModuleRow(
        "cell_mechanics", "Contact and adhesion",
        "Physical forces between neighbouring tissue cells.",
        "cognisom/modules/cell_mechanics_module.py", OFF,
        "",
        "Off by default on purpose: its stiffnesses have nothing in the "
        "parameter library behind them, so switching it on would move "
        "every cell in every preset on a guess."),
)


def modules_by_wiring(wiring: str) -> List[ModuleRow]:
    return [m for m in MODULES if m.wiring == wiring]


# ── What is known to be wrong ────────────────────────────────────────

@dataclass(frozen=True)
class Limitation:
    """Something known to be wrong or missing, and what would fix it."""

    what: str
    why_it_matters: str
    #: What would have to change. Never "more work".
    to_lift_it: str


LIMITATIONS: Tuple[Limitation, ...] = (
    Limitation(
        "Every shipped preset is better perfused than a real tumour.",
        "At the default 22 um vessel pitch no cell sits more than about "
        "16 um from a capillary and none is hypoxic, against the "
        "90-140 um at which Primeau 2005 found tumour cells seeing no "
        "detectable doxorubicin. Three mechanisms are therefore nearly "
        "inert in every preset: drug penetration, the lactate gate, and "
        "most hypoxia. This is a DEFAULT, not a missing capability -- "
        "the vessel pitch is already a run parameter, and measured on "
        "the section layout a 60 um pitch puts the worst cell 46 um "
        "from a vessel and a 180 um pitch puts it at 113-143 um across "
        "five seeds, inside Primeau's band.",
        "Not new code, but two things before trusting such a run. The "
        "Krogh calibration was anchored at the 22 um pitch, where every "
        "cell sits inside a Krogh cylinder; a sparse lattice runs it "
        "exactly where it was never checked. And the vessel jitter is a "
        "FRACTION of the pitch, so the worst distance varies by 1 um "
        "across seeds at the default and by 60 um at a 400 um pitch -- "
        "past about 180 um which cells starve depends more on the seed "
        "than on the pitch, so a sparse preset has to be reported "
        "across seeds rather than quoted from one."),
    Limitation(
        "AR drive varies between cells, and the division rate cannot "
        "see it.",
        "The variation is real and sourced, and it is on by default at "
        "a log-scale sigma of 0.34 -- MEASURED, 2026-11-24: across 24 "
        "hormone-therapy-naive prostate cancers (3,147 malignant cells, "
        "9 donors) AR programme activity varies between cancer cells "
        "inside one tumour at a coefficient of variation of about 0.46, "
        "with 4.4x the variance of an expression-matched null gene set "
        "in 9 of 9 donors against 1.1x for a housekeeping control. It "
        "is an UPPER BOUND on the spread of the signalling fraction, "
        "since it measures the transcriptional readout rather than "
        "receptor occupancy. See "
        "cognisom/validation/ar_heterogeneity_singlecell.py. Each "
        "cancer cell carries an intrinsic drive multiplier assigned "
        "deterministically from its id, so no random draw moves a "
        "pinned count, and inherited exactly by its daughters. In the "
        "shipped ring that spans 0.545 to 1.787. "
        "BUT BOTH AR COUPLINGS -- the division interval and the "
        "androgen-withdrawal death hazard -- read SUPPRESSION, which is "
        "signalling with each cell's own drive divided out, so a cell "
        "born at 0.55 of median drive divides exactly as fast as one "
        "born at 1.79. MEASURED, 2026-12-06: a 48-hour run at sigma "
        "0.34 returns the same cancer, division and death counts as one "
        "at sigma 0, to the integer. So the variation reaches absolute "
        "signalling, PSA and the resistance readouts, and reaches "
        "proliferation not at all. The external evidence for a GRADED "
        "coupling across the normal range (493 TCGA prostate tumours, "
        "rho +0.41) therefore still has nothing in the engine to "
        "correspond to -- a run cannot tell you that the cells with "
        "more AR drive are the ones dividing faster. The paired "
        "pre/post-ADT evidence (24 biopsies, rho +0.49) is a different "
        "quantity and IS reproduced, because it measures change within "
        "a patient under treatment, which is what suppression is.",
        "A sourced per-cell dose-response, which is the thing nobody "
        "has measured. Keying division on absolute signalling instead "
        "was tried and withdrawn: it grades untreated cells but cannot "
        "grade an agonist-driven subclone, which sits at 3.05x drive "
        "and so stays above the 0.95 saturation band for 19,997 of "
        "20,000 carriers. The resistant arm then outgrew vehicle by 33% "
        "(256 cancer cells against 192 at 48 h) while Balbas 2013 "
        "measured the two as equivalent -- and every growth number in "
        "that paper is a bulk population readout, so it cannot be "
        "re-read as a per-cell claim to escape this. No band value "
        "fixes it either, and raising the band is worse than leaving "
        "it: letting AR above eugonadal shorten the cycle means a cell "
        "at 1.5x divides 50% faster, while supraphysiological androgen "
        "is in fact growth-SUPPRESSIVE in prostate cancer. What would "
        "lift it is a measurement of per-cell AR activity paired with a "
        "per-cell proliferation marker in the SAME cells of one tumour, "
        "which would fix the shape of the response below saturation "
        "instead of leaving it proportional by assumption. The "
        "cross-tumour correlation cannot do that job: "
        "ar_proliferation_tcga.py pre-specifies in writing that its "
        "positive result is not evidence for the model."),
    Limitation(
        "Methylation is computed and read by nothing.",
        "The epigenetic module tracks five genes in every cell and "
        "plots two curves, and no cell's behaviour depends on either. A "
        "reader watching those curves move would reasonably assume they "
        "are driving something.",
        "Wire get_expression_modifier() into transcription in the "
        "molecular module -- which needs a sourced magnitude for how "
        "much promoter methylation suppresses expression, not just the "
        "wire."),
    Limitation(
        "The demo patient's HLA typing is a population default.",
        "It is not derived from that patient's own reads, so the "
        "neoantigen results are conditioned on an assumption about them "
        "rather than a measurement of them.",
        "Type the HLA from the patient's sequencing. The NK licensing "
        "model already refuses an unmeasured typing rather than "
        "inventing one, so that half is waiting on the data."),
    Limitation(
        "The T-cell receptor repertoire is generated, not sequenced.",
        "Which clone recognises which peptide is a property of the "
        "generator, not of the patient.",
        "Ingest real TCR sequencing and match against it."),
    Limitation(
        "Every T cell is tumour-reactive by default.",
        "Scheper 2019 measured about 10% in ovarian and colorectal "
        "tumours, and found none at all in two of four patients. The "
        "engine's default is certainly wrong in the generous direction. "
        "The number is opt-in rather than applied silently, and the "
        "recorded demo does set it to 10% -- so the demo is not running "
        "on the generous default, but another run might.",
        "A prostate measurement, or a sensitivity analysis across the "
        "range that paper allows."),
    Limitation(
        "No helper T cells and no lymph-node priming.",
        "T cells arrive already able to kill, so the simulation cannot "
        "represent a response that fails because it was never primed.",
        "A lymph node compartment with antigen presentation, and "
        "trafficking in and out of the tissue."),
    Limitation(
        "No fibroblasts, stroma, nerves, or endocrine axis beyond "
        "androgen.",
        "The cells that make up much of a real tumour's mass are "
        "absent, so anything they would do -- stiffening the matrix, "
        "suppressing an immune response, feeding a tumour cell -- is "
        "absent with them.",
        "Each as a cell type with sourced parameters, in the order the "
        "evidence allows. The signalling module exists so that adding "
        "one is a declaration rather than four edits in two files."),
    Limitation(
        "Subclones are spread evenly through the tumour.",
        "A real resistant subclone is usually one contiguous patch, "
        "which changes how quickly immune cells and drug can reach it.",
        "Seed the subclone as a contiguous region and measure how much "
        "the geometry matters."),
    Limitation(
        "The macrophage per-contact rate's magnitude is unsourced.",
        "The gate in front of it is measured -- a macrophage eats "
        "nothing that is not both opsonised and stripped of CD47 "
        "protection (Dooling 2023) -- but how often it succeeds once "
        "licensed is an estimate. In every shipped preset the gate is "
        "shut, so macrophages kill nothing at all.",
        "A measured per-contact phagocytosis fraction against a solid "
        "tumour cell. Searches have not found one."),
    Limitation(
        "A day to a week of simulated time, against months of clinical "
        "response.",
        "The longest shipped run is a simulated week. Resistance, "
        "castration escape and radiographic response all play out over "
        "months, so nothing here can be compared to a clinical endpoint "
        "directly. And the horizon hides a drug assumption: the engine "
        "applied treatment as a step at full effect from hour 0, which "
        "is fair over a day and not over months, because "
        "enzalutamide's own sourced pharmacokinetics (Gibbons 2015, "
        "PMID 25917876) give a 5.8-day half-life and steady state only "
        "by day 28. A simulated WEEK is near 57% of steady-state "
        "exposure, so the shipped default OVERSTATES early drug "
        "effect.",
        "Cost is probably not the obstacle, but it is NOT yet cleanly "
        "measured: on 2026-11-24 a full-module section run on the "
        "measured clock took 7.9 seconds per simulated hour over one "
        "day and 21.4 over one week, and both were timed while test "
        "suites shared the machine, so neither is a number to plan "
        "on. Taken as a range, 90 days is between about 5 and 13 "
        "hours of wall clock. What is solid is that the measured "
        "clock divides cancer roughly every 46 days, so the cell "
        "count stays near 2,000 and the cost does not compound -- 90 "
        "days is a long job "
        "rather than out of reach. What a long run needs "
        "instead is the pharmacology to be time-dependent, and that "
        "part now EXISTS and is off by default: pass "
        "drug_accumulation_half_life_days (5.8 for enzalutamide) and "
        "exposure follows 1 - 2^(-t/half-life) instead of starting at "
        "full effect. The curve is a cross-check rather than an "
        "assumption -- built from the sourced half-life it reaches "
        "96.5% on day 28, independently where the same paper puts "
        "steady state. Still missing for a true months-long run: a "
        "loading dose, missed doses, washout after stopping, and NK "
        "and T-cell dynamics over months rather than days."),
)


# ── Tables read from the engine, never retyped ───────────────────────

def signal_rows() -> List[Dict[str, object]]:
    """The diffusing signals, READ from the signalling inventory.

    "Changes a run" is the column to read first: no means the engine
    solves this field every step and nothing in a default run consumes
    it.
    """
    from cognisom.modules.signalling import inventory

    rows = []
    for entry in inventory():
        rows.append({
            "Signal": entry.molecule,
            "Field": entry.name,
            "Made by": entry.made_by,
            "Read by": entry.read_by,
            "Changes a run": "yes" if entry.wired else "no",
            "Transport": f"{entry.diffusion.value:g} {entry.diffusion.unit}",
            "Status": entry.diffusion.status,
        })
    return rows


def kill_rows() -> List[Dict[str, object]]:
    """Every number on the kill path, READ from kill_calibration."""
    from cognisom.engine.py.immune.kill_calibration import calibration_report

    rows = []
    for key, row in sorted(calibration_report().items()):
        low, high = row["range"]
        rows.append({
            "Parameter": key.replace("_", " "),
            "Value": f"{row['value']:g}",
            "Plausible range": f"{low:g} - {high:g}",
            "Status": row["status"],
            "Source": row["source"],
        })
    return rows


def status_counts() -> Dict[str, int]:
    """How many kill-path numbers sit at each provenance status.

    Ordered most to least trustworthy, which is the order the page shows
    them in. The page used to call ``sorted()`` on these keys, so the
    public legend ran alphabetically by the engine's own spelling --
    "ESTIMATE, calibration-choice, derived, sourced" -- an order that
    means nothing to a reader and reversed the one the cells page used.
    A grade with no numbers at it is left out rather than shown as zero.
    """
    counts: Dict[str, int] = {}
    for row in kill_rows():
        key = str(row["Status"])
        counts[key] = counts.get(key, 0) + 1
    return {word: counts[word] for word in ENGINE_ORDER if word in counts}


def validation_rows() -> List[Dict[str, str]]:
    """What has been tested against something outside the model.

    Read from ``capabilities.py`` so the methods page and the roadmap
    page cannot disagree about what has been validated.
    """
    from cognisom.dashboard.capabilities import LAYERS

    rows = []
    for layer in LAYERS:
        if layer.title != "Validation":
            continue
        for cap in layer.rows:
            rows.append({
                "Claim": cap.name,
                "Status": cap.status,
                "What it rests on": cap.note or "—",
                "Evidence": tuple(cap.evidence),
            })
    return rows


def cited_paths() -> List[str]:
    """Every repository path this module names, for the test to check."""
    paths = [row.source for row in MODULES] + [NARRATIVE]
    for row in validation_rows():
        paths.extend(row["Evidence"])
    return paths
