"""The methods page cannot describe an engine other than the one that runs.

``/?page=methods`` tells a scientist how each quantity is computed and
how far to trust it. A page like that fails in two directions, and both
are quiet:

* it goes STALE -- a module is added, or its behaviour changes, and the
  description keeps saying the old thing;
* it goes GENEROUS -- a mechanism that computes numbers nobody reads is
  described as though it drives the simulation, because the sentence
  describing it was written when someone intended to wire it.

So the page is generated from ``cognisom/dashboard/methods.py``, its
signal, kill and validation tables are READ from the engine rather than
retyped, and this file holds the rules. The sharpest of them is
``test_the_inert_modules_really_are_inert``: the page states, in public,
that methylation is computed and read by nothing, and that claim is
checked against the repository by AST rather than taken on trust.

If that test fails, something was WIRED. The fix is to flip the row to
``CHANGES`` and say what it now drives -- never to loosen the test.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from cognisom.dashboard.methods import (
    CHANGES, STATUS_BADGE, STATUS_MEANING, LIMITATIONS, MODULES, NARRATIVE, OFF, REPORTS_ONLY, WIRING,
    cited_paths, kill_rows, modules_by_wiring, signal_rows, status_counts,
    validation_rows,
)

from cognisom.provenance import ENGINE, ENGINE_ORDER, Provenance

REPO = Path(__file__).resolve().parent.parent
PAGES = REPO / "cognisom" / "dashboard" / "_pages"
METHODS = PAGES / "47_methods.py"


# ── the inventory matches the engine ─────────────────────────────────

def _default_modules() -> dict:
    """What an ordinary run enables, read from EngineRunner itself.

    Not a list copied into this file: that is exactly how a new module
    would ship undescribed.
    """
    from cognisom.dashboard.engine_runner import EngineRunner

    return EngineRunner(duration=0.0).modules_enabled


#: The four solver back-ends are alternative integrators, not biology,
#: and the page says so rather than giving each a row.
SOLVERS = {"ode", "bngl", "hybrid", "smoldyn"}


def test_every_module_an_ordinary_run_enables_has_a_row():
    described = {m.key for m in MODULES}
    enabled = {k for k, on in _default_modules().items()
               if on and k not in SOLVERS}
    missing = sorted(enabled - described)
    assert not missing, (
        f"these modules run in a default simulation and the methods page "
        f"does not describe them: {missing}. Add a row to "
        "cognisom/dashboard/methods.py saying what each computes and "
        "whether anything reads it.")


def test_no_row_describes_a_module_the_engine_cannot_register():
    from cognisom.dashboard import engine_runner

    source = (REPO / "cognisom" / "dashboard" / "engine_runner.py").read_text()
    for row in MODULES:
        assert f'"{row.key}": ' in source, (
            f"methods.py has a row for {row.key!r}, which EngineRunner "
            "does not register under that name")
    assert engine_runner  # the import is the point: the names must resolve


def test_a_row_marked_off_by_default_really_is_off():
    enabled = _default_modules()
    for row in modules_by_wiring(OFF):
        assert not enabled.get(row.key, False), (
            f"{row.key!r} is described as off by default and a default run "
            "enables it")


def test_a_row_marked_wired_is_enabled_in_a_default_run():
    enabled = _default_modules()
    for row in MODULES:
        if row.wiring == OFF:
            continue
        assert enabled.get(row.key, False), (
            f"{row.key!r} is described as running in a default run and it "
            "is not enabled")


def test_every_cited_path_is_in_the_repository():
    missing = [p for p in cited_paths() if not (REPO / p).is_file()]
    assert not missing, f"methods.py cites files that are not here: {missing}"


def test_the_narrative_document_exists():
    assert (REPO / NARRATIVE).is_file()


def test_statuses_are_the_known_three_and_no_module_appears_twice():
    assert {m.wiring for m in MODULES} <= set(WIRING)
    keys = [m.key for m in MODULES]
    assert len(keys) == len(set(keys))


# ── the honest column has to mean something ──────────────────────────

def test_the_page_is_not_a_brochure():
    """A methods page on which everything is load-bearing and nothing is
    wrong is a page nobody checked."""
    assert modules_by_wiring(REPORTS_ONLY), (
        "no module is marked 'reported only'. Either something was wired "
        "-- in which case say what it drives -- or the honest column has "
        "quietly become decoration.")
    assert len(LIMITATIONS) >= 8


def test_the_claim_about_the_demo_matches_the_demo_that_shipped():
    """A limitation says the recorded demo sets the tumour-reactive T
    fraction to 10% rather than running on the generous default. That
    is a claim about an artefact, and artefacts get re-recorded."""
    import json

    facts = json.loads(
        (REPO / "cognisom" / "dashboard" / "assets"
         / "demo_run.json").read_text())
    assert facts.get("reactive_t_fraction") == 0.1, (
        f"the shipped recording used reactive_t_fraction="
        f"{facts.get('reactive_t_fraction')!r}, and the methods page "
        "tells readers it is 10%")
    # And the engine default really is the generous one, which is the
    # other half of the same sentence.
    from cognisom.modules.immune_module import ImmuneModule

    mod = ImmuneModule({})
    assert mod.tcell_tumour_reactive_fraction is None, (
        "the tumour-reactive fraction is no longer opt-in; the page says "
        "every T cell is reactive unless a run sets it")


def test_every_limitation_says_what_would_lift_it():
    for lim in LIMITATIONS:
        assert lim.what.strip() and lim.why_it_matters.strip()
        assert len(lim.to_lift_it) > 40, (
            f"{lim.what!r} has no real remedy; 'more work' is not one")
        assert "more work" not in lim.to_lift_it.lower()


def test_the_division_example_describes_the_code_that_runs():
    """The page's headline worked example, held to the engine.

    It first said "division needs three things at once: the clock, AR
    signalling above the dependence threshold, and the timer". Wrong in
    form: AR does not gate division at all. It STRETCHES the interval --
    `division_time /= signalling` below a dead band -- so the gate is
    two-way (timer and clock) and AR is a multiplier. The page now says
    that, and this pins the parts a reader could check.
    """
    import inspect

    from cognisom.modules import cellular_module as cm

    row = next(m for m in MODULES if m.key == "cellular")
    assert str(cm.AR_INTACT_ABOVE) in row.worked_example, (
        f"the dead band is {cm.AR_INTACT_ABOVE} and the page's division "
        "example does not name it")

    src = inspect.getsource(cm.CellularModule)
    # The one-sided test, and the division rather than multiplication.
    # SUPPRESSION since 2026-12-06, not absolute signalling: the page
    # names the same quantity, and the reason is in both.
    assert "suppression < AR_INTACT_ABOVE" in src, (
        "the AR/division coupling is no longer the one-sided test the "
        "page describes")
    assert "division_time = division_time / max(suppression" in src, (
        "AR no longer stretches the division interval by dividing by "
        "the suppression fraction, so the page's worked example -- 'a "
        "cell at half suppression takes twice as long' -- is wrong")
    assert "_ar_suppression(cell_id)" in src, (
        "the division gate must read suppression, with intrinsic AR "
        "drive divided out; reading absolute signalling makes an "
        "agonist-driven arm outgrow vehicle -- see "
        "test_an_agonist_is_applied_as_activation")
    # And the gate really is the timer AND the clock, nothing else.
    assert "cell.age >= division_time and self._division_permitted" in src, (
        "the division gate changed shape; re-read it and update the "
        "page's example")
    gate = inspect.getsource(cm.CellularModule._division_permitted)
    assert "circadian" in gate and "can_divide" in gate


def test_every_module_row_that_changes_a_run_shows_its_work():
    for row in modules_by_wiring(CHANGES):
        assert len(row.worked_example) > 80, (
            f"{row.key!r} changes a run and the page does not say how it "
            "reaches its answer, which is the whole question this page "
            "exists to answer")


#: A cell or death COUNT in prose, e.g. "1,712" or "14 cells".
_A_COUNT = re.compile(r"\b\d{1,3}(?:,\d{3})+\b|\b\d+\s+(?:cells|deaths)\b")
#: The two things a count needs before it can be reproduced or re-checked.
_A_LAYOUT = re.compile(r"\b(?:slab|SLAB|ring|RING|section|SECTION)\b")
_A_DURATION = re.compile(r"\b\d+(?:\.\d+)?\s*(?:h|hours?|days?|week)\b")


def test_a_quoted_count_names_the_run_that_produced_it():
    """A number with no configuration beside it cannot be re-checked.

    This is the rot that actually happened. The lymphatic row said the
    sink "removes 2 cells under enzalutamide and 5 untreated -- a real
    sink, and a small one beside the 175 and 26 deaths from other
    causes", naming neither layout nor tumour fraction. Adding the
    tumour's own turnover on 2026-12-21 moved every one of those four
    numbers and no test noticed, because none of them was pinned
    anywhere; the page went on serving them on cognisom.com. Worse, the
    configuration could not be recovered afterwards -- three candidate
    layouts each reproduced some of the four and none reproduced all,
    so the claim could not even be CORRECTED without re-deciding what
    it had been about.

    The property, not the measurement: a count has to arrive with the
    layout and the duration that produced it. Re-measuring then has
    somewhere to start, and a reader can tell whether the number is
    about their run.

    Scope is deliberately the worked example, the field whose whole job
    is to show the work. ``limitation`` also carries counts -- the
    epigenetic row's cost measurement among them -- and naming the run
    for those would mean re-measuring them, which is a separate task.
    """
    unconfigured = []
    for row in MODULES:
        example = row.worked_example or ""
        if not _A_COUNT.search(example):
            continue
        if not (_A_LAYOUT.search(example) and _A_DURATION.search(example)):
            unconfigured.append((row.key, _A_COUNT.findall(example)[:4]))
    assert not unconfigured, (
        "these worked examples quote a count without naming the run "
        f"behind it: {unconfigured}. Give the layout (slab/ring/section) "
        "and the duration, so the number can be re-measured when the "
        "engine moves under it.")


#: The functions by which an "inert" module could change a cell's fate.
#: Each maps a module key to the call that would do it.
_INERT_ESCAPE_HATCHES = {
    "epigenetic": "get_expression_modifier",
}


@pytest.mark.parametrize("key,func", sorted(_INERT_ESCAPE_HATCHES.items()))
def test_the_inert_modules_really_are_inert(key, func):
    """The page's sharpest public claim, held by AST.

    The methods page says methylation is computed, plotted, and read by
    nothing. Measured on 2026-11-13: the epigenetic module tracks ~2,000
    cells, costs ~2.5% of every engine step and takes ~31,000 random
    draws per step, and ``get_expression_modifier`` -- the one function
    through which methylation could reach transcription -- has no caller
    outside the module that defines it.

    This scans every call site in the package for that name. If it
    fails, the module was WIRED: flip its row to CHANGES and say what it
    drives. Do not delete this test to make the page's old sentence
    true again.
    """
    owner = REPO / "cognisom" / "modules" / f"{key}_module.py"
    assert owner.is_file(), owner

    callers = []
    for path in (REPO / "cognisom").rglob("*.py"):
        if path == owner:
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:                                  # noqa: PERF203
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = (fn.attr if isinstance(fn, ast.Attribute)
                    else fn.id if isinstance(fn, ast.Name) else None)
            if name == func:
                callers.append(f"{path.relative_to(REPO)}:{node.lineno}")

    assert not callers, (
        f"{key}.{func}() now has callers: {callers}. The methods page "
        f"says this module is computed and read by nothing, which is no "
        "longer true -- flip its row from REPORTS_ONLY to CHANGES and "
        "describe what it drives.")


# ── the tables are read, not retyped ─────────────────────────────────

def test_the_signal_table_is_the_engine_inventory():
    from cognisom.modules.signalling import inventory

    rows = signal_rows()
    inv = inventory()
    assert len(rows) == len(inv)
    assert [r["Field"] for r in rows] == [e.name for e in inv]
    # The claim: not every field the engine solves is consumed. The
    # number is pinned beside it -- if it moves because something was
    # wired, re-measure and update the page's sentence, do not re-pin.
    wired = sum(1 for r in rows if r["Changes a run"] == "yes")
    assert 0 < wired < len(rows), (
        "either nothing reads any field, or everything does; both mean "
        "the 'changes a run' column has stopped distinguishing anything")
    assert wired == 3, (
        f"{wired} of {len(rows)} fields are wired, not 3. Re-measure and "
        "update section 2's sentence on the page; do not re-pin.")


def test_the_kill_table_covers_every_calibrated_number():
    from cognisom.engine.py.immune.kill_calibration import calibration_report

    report = calibration_report()
    rows = kill_rows()
    assert len(rows) == len(report), (
        "the page's kill table and kill_calibration disagree about how "
        "many numbers are on the kill path")
    shown = {str(r["Parameter"]).replace(" ", "_") for r in rows}
    assert shown == set(report)


def test_every_kill_row_names_a_source_and_a_range():
    for row in kill_rows():
        assert str(row["Source"]).strip(), row["Parameter"]
        assert "-" in str(row["Plausible range"]), row["Parameter"]


def test_every_provenance_label_the_engine_uses_is_explained():
    """A label with no gloss reads as 'fine'.

    'calibration-choice' arrived on the kill path without a badge or a
    meaning on the page, and rendered as a grey word a reader would
    skim past. The page falls back rather than crashing, so only a test
    catches it.

    This used to grep the page's source for a quoted literal, which was
    a proxy for the real question and stopped being even that once the
    badge keys were derived from the provenance enum rather than retyped.
    It now asks the maps directly, which is also why they live in
    ``methods.py`` and not in the page.
    """
    for status in status_counts():
        assert status in STATUS_BADGE, (
            f"the kill path uses the provenance label {status!r} and the "
            "methods page has no badge for it, so it renders as a grey "
            "word")
        assert status in STATUS_MEANING, (
            f"the kill path uses the provenance label {status!r} and the "
            "methods page never says what it means")
        assert STATUS_MEANING[status].strip(), status


def test_the_provenance_split_is_ordered_most_trustworthy_first():
    """The page shows these as a row of metrics and then a legend.

    Both iterate ``status_counts()`` directly now. The page used to sort
    the keys alphabetically, which put ESTIMATE first and sourced last --
    the reverse of what the cells page showed for the same five grades.
    """
    order = list(status_counts())
    expected = [w for w in ENGINE_ORDER if w in set(order)]
    assert order == expected, (
        f"status_counts() must come back in rank order, got {order}")
    assert order[0] == ENGINE[Provenance.MEASURED], (
        "the best-evidenced grade leads the public split")


def test_the_page_badges_and_explains_the_same_set_of_labels():
    """Two maps, independently written, used side by side in one line.

    The page renders ``badge + meaning`` together, so a label present in
    one map and absent from the other produces half a row.
    """
    assert set(STATUS_BADGE) == set(STATUS_MEANING)
    unknown = [s for s in STATUS_BADGE if s not in ENGINE.values()]
    assert not unknown, (
        f"these are badged but are not spellings the engine uses: {unknown}; "
        "the keys come from cognisom.provenance.ENGINE")


def test_the_provenance_split_still_admits_estimates():
    counts = status_counts()
    assert sum(counts.values()) == len(kill_rows())
    assert counts.get("ESTIMATE", 0) > 0, (
        "no kill-path number is labelled an estimate. Either every one "
        "was sourced -- worth celebrating and worth checking -- or a "
        "label was quietly promoted.")


def test_the_validation_table_comes_from_capabilities():
    from cognisom.dashboard.capabilities import LAYERS

    rows = validation_rows()
    expected = [row for layer in LAYERS if layer.title == "Validation"
                for row in layer.rows]
    assert rows, "the Validation layer disappeared from capabilities.py"
    assert [r["Claim"] for r in rows] == [c.name for c in expected]


# ── rendered, not just parsed ────────────────────────────────────────

def _render(path: Path):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(path), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _all_text(at) -> str:
    parts = [m.value for m in at.markdown]
    parts += [c.value for c in at.caption]
    parts += [w.value for w in at.warning]
    parts += [i.value for i in at.info]
    return "\n".join(str(p) for p in parts)


@pytest.fixture(scope="module")
def rendered():
    return _render(METHODS)


def test_the_page_renders_every_module_with_its_code_link(rendered):
    text = _all_text(rendered)
    for row in MODULES:
        assert row.title in text, row.title
        assert f"cognisom/blob/main/{row.source}" in text, row.source


def test_every_worked_example_is_visible_on_the_page(rendered):
    """The page's whole purpose, and it was invisible.

    The worked examples sat inside st.expander. AppTest cannot see
    st.markdown nested in one -- which is how a production render check
    found them missing -- and nor can a reader who does not click
    eleven times. They are open now, and this is what keeps them open.
    """
    text = _all_text(rendered)
    for row in MODULES:
        if not row.worked_example:
            continue
        assert row.worked_example[:60] in text, (
            f"{row.key}'s worked example does not reach the rendered "
            "page. If it went back inside an expander, take it out: "
            "this is the content the page exists to show")


def test_the_page_renders_every_limitation_in_full(rendered):
    """Visible, not folded away.

    These were behind expanders first, and AppTest could not see them --
    which was the honest answer: nor could a reader who did not click.
    A page whose purpose is to say what is wrong must say it on the
    page, so the remedy is checked here too, not just the headline.
    """
    text = _all_text(rendered)
    for lim in LIMITATIONS:
        assert lim.what in text, lim.what
        assert lim.to_lift_it[:40] in text, (
            f"{lim.what!r} is listed without what would lift it")


def test_the_page_links_the_narrative_document(rendered):
    assert f"cognisom/blob/main/{NARRATIVE}" in _all_text(rendered), (
        "the page must link the narrative, since it is where the prose "
        "explanation lives")


def test_the_page_renders_every_kill_parameter_with_its_source(rendered):
    text = _all_text(rendered)
    for row in kill_rows():
        assert str(row["Parameter"]) in text, row["Parameter"]
        # The source sentence, not just the name: a table of numbers
        # without provenance is what this page exists to replace.
        assert str(row["Source"])[:40] in text, row["Parameter"]


def test_the_page_renders_every_signal_with_who_reads_it(rendered):
    """'Read by' is a sentence, and the section exists to carry it.

    It was an st.dataframe first, which clips a sentence to one line --
    hiding the column the section is for.
    """
    text = _all_text(rendered)
    for row in signal_rows():
        assert str(row["Field"]) in text, row["Field"]
        assert str(row["Read by"])[:50] in text, (
            f"{row['Field']} is listed without who reads it")
    assert "Read by nothing" in text, (
        "the page no longer marks any field as consumed by nothing; "
        "re-measure before assuming everything got wired")


def test_the_page_says_which_modules_drive_nothing(rendered):
    """The distinction the page is built around must survive rendering."""
    text = _all_text(rendered)
    assert "Reported only" in text
    for row in modules_by_wiring(REPORTS_ONLY):
        assert row.caveat[:40] in text, row.key


def test_the_page_states_the_external_validations_and_the_null(rendered):
    text = _all_text(rendered)
    assert "592 TCGA" in text, (
        "the page must name the falsifiable test that passed")
    assert "493 TCGA" in text, (
        "the page must name the prostate replication -- the engine models "
        "prostate, so a reader needs to know the mechanism was tested "
        "there and not only in colorectal")
    assert "p = 0.55" in text, (
        "the page must name the pre-specified outcome test that was null; "
        "a methods page that reports only its successes is a brochure")


def test_the_ar_proliferation_test_is_still_pre_specified():
    """A pre-specified test is worth something only while it is.

    The AR/proliferation result (rho +0.41 on 493 TCGA prostate
    tumours) is the engine's second external test and the only one
    touching its drug arm. Its whole value rests on the prediction, the
    confounder, the positive control and the refutation rule having
    been fixed before the data was fetched. These check the structure
    that makes that claim auditable.
    """
    import inspect

    from cognisom.validation import ar_proliferation_tcga as v

    # The refutation rule is a constant, not something derived from the
    # data at run time.
    assert v.REFUTE_RHO == -0.1 and v.REFUTE_P == 0.05, (
        "the refutation rule moved. It was fixed before the data was "
        "seen; changing it retroactively turns the test into a search")
    src = inspect.getsource(v.run)
    assert "REFUTE_RHO" in src and "REFUTE_P" in src, (
        "run() no longer uses the declared refutation constants")

    # Not circular: AR itself is the positive control and must not be
    # inside the signature it validates.
    assert v.AR_GENE not in v.AR_ACTIVITY, (
        "AR is in its own activity signature, so the positive control "
        "checks the signature against itself")

    # No gene may sit in two of the three signatures, or the
    # correlation would be partly a gene against itself.
    sets = {"ar": set(v.AR_ACTIVITY), "proliferation": set(v.PROLIFERATION),
            "stroma": set(v.STROMA)}
    for a, b in (("ar", "proliferation"), ("ar", "stroma"),
                 ("proliferation", "stroma")):
        overlap = sets[a] & sets[b]
        assert not overlap, f"{a} and {b} share {sorted(overlap)}"

    # The confounder is partialled out, not merely mentioned.
    assert "partial_spearman" in src and "stroma" in src

    # The docstring has to carry the result AND the retraction, because
    # the pre-specified confounder direction turned out to be wrong.
    doc = v.__doc__ or ""
    assert "WAS WRONG" in doc, (
        "the docstring no longer records that the pre-specified "
        "confounder direction was wrong; that correction is part of the "
        "result, not a blemish on it")
    assert "cannot show" in doc.lower() and "causal" in doc.lower(), (
        "the docstring must keep saying this is cross-sectional and "
        "does not establish the causal claim")


def test_the_paired_adt_test_uses_the_same_signatures():
    """The two AR tests are only comparable while they share gene sets.

    The paired pre/post-ADT test (rho +0.49 on 24 matched pairs) exists
    to put the cross-sectional result under a within-patient design.
    That comparison is worth nothing if the signatures drifted, so the
    paired module must IMPORT them rather than retype them.
    """
    import inspect

    from cognisom.validation import ar_proliferation_paired_adt as paired
    from cognisom.validation import ar_proliferation_tcga as cross

    assert paired.AR_ACTIVITY is cross.AR_ACTIVITY, (
        "the paired test no longer shares the AR signature object with "
        "the cross-sectional one, so the two results are not comparable")
    assert paired.PROLIFERATION is cross.PROLIFERATION
    assert paired.REFUTE_RHO is cross.REFUTE_RHO
    assert paired.REFUTE_P is cross.REFUTE_P

    src = inspect.getsource(paired)
    # The alias trap: it must use the canonical lookup, never xrefs,
    # and must verify the symbol that comes back.
    assert "lookup/symbol" in src and "xrefs/symbol" not in paired.ENSEMBL, (
        "gene resolution must use Ensembl's canonical lookup; xrefs "
        "returns aliases, where AR matches amphiregulin")
    assert "display_name" in src, (
        "resolve_genes no longer checks that Ensembl returned the symbol "
        "that was asked for -- that check is what stops a silent "
        "substitution of KLKB1 for KLK3")

    doc = paired.__doc__ or ""
    assert "CORRECTION" in doc, (
        "the docstring no longer carries the correction that specimen "
        "type is not PERFECTLY confounded with timepoint; that was a "
        "pre-specified claim that turned out wrong and it stays on the "
        "record")
    assert "NOT RULED OUT" in doc, (
        "the docstring must keep saying the specimen confound is argued "
        "to cancel rather than shown to")

    # The data is fetched, not vendored, like the cBioPortal tests.
    repo_copy = REPO / "cognisom" / "data" / "GSE111177"
    assert not repo_copy.exists(), (
        "the GEO series was vendored into the repository. The other "
        "external tests fetch live; a committed third-party dataset "
        "also needs a NOTICE entry for its licence")


def test_the_external_test_runs_the_same_way_on_every_cohort():
    """The replication is only worth something if nothing was re-tuned.

    Changing the cohort must change the cohort and nothing else: the
    gene sets, the reference gene and the refutation rule are module
    constants, and ``run`` takes the study as its only argument. A
    per-cohort threshold or gene list would turn an out-of-sample test
    into a search, and the capabilities note claims it is not one.
    """
    import inspect

    from cognisom.validation import hypoxia_mhc1_tcga as v

    assert set(v.COHORTS) == {"colorectal", "prostate"}, (
        f"cohorts are now {sorted(v.COHORTS)}. Every cohort that is run "
        "must be reported -- update the module docstring and the "
        "capabilities note, which both say exactly two were run")
    params = inspect.signature(v.run).parameters
    assert list(params) == ["study"], (
        "run() takes something other than the study alone, so a cohort "
        "could be given its own parameters")
    src = inspect.getsource(v.run)
    for cohort in v.COHORTS.values():
        assert cohort not in src, (
            f"run() mentions {cohort!r} by name, so it can behave "
            "differently per cohort")


def test_the_page_starts_no_simulation_and_reads_no_patient(rendered):
    source = METHODS.read_text()
    for forbidden in ("EngineRunner", "streamlit_page_gate", "run_simulation"):
        assert forbidden not in source, (
            f"{forbidden} on a public page: it must stay read-only")


def test_the_route_is_public_and_the_page_calls_no_gate():
    app = (REPO / "cognisom" / "dashboard" / "app.py").read_text()
    assert '"methods": ("47_methods.py"' in app
    assert '_query.get("page") in _PUBLIC_PAGES' in app


def test_the_page_survives_the_exec_that_actually_serves_it(tmp_path):
    """The only way a visitor reaches this page.

    ``app.py`` serves a public route with
    ``exec(compile(page.read_text(), ...))``, so the page runs with
    ``__file__`` pointing at app.py and not at itself. A page that
    resolves an asset from ``__file__`` works perfectly under AppTest
    and breaks for every real visitor -- which is why 44_roadmap.py
    resolves its video directory from the package instead.

    Rendering the page directly, as the tests above do, cannot catch
    that. This reproduces the exec.
    """
    shim = tmp_path / "exec_shim.py"
    shim.write_text(
        "from pathlib import Path\n"
        f"_p = Path({str(METHODS)!r})\n"
        'exec(compile(_p.read_text(), str(_p), "exec"))\n')
    at = _render(shim)
    text = _all_text(at)
    assert "How the simulation works" in str(at.title[0].value)
    for row in MODULES:
        assert row.title in text, (
            f"{row.title!r} is missing when the page is served the way "
            "app.py serves it, though it renders when run directly")


def test_the_page_stamps_the_commit_it_was_generated_from():
    page = METHODS.read_text()
    assert "COGNISOM_GIT_SHA" in page
    assert "/commit/" in page
