"""A patient's genome decides whether castration can KILL his cancer cells.

This is the only place a genome reaches cell death rather than antigen
presentation, and until now it could not be reached by a patient at all.

What was already here, and worked: ``ParameterBridge`` holds the Westin
1995 rule (PMID 7778676), ``cellular_module`` reads
``ar_dependent_fraction`` and marks cells ``ar_dependent``, and
``test_the_genome_decides_the_castration_response`` proves at 72 h that a
blocked tumour takes zero androgen-withdrawal deaths while a responding
one loses cells. What was missing: the bridge fires only off a stored
``SimulationScenario``'s ``gene_ids``, and NO patient flow builds one --
``resolve_treatment`` passes the patient's variants as ``tags``, not
``gene_ids``. So every patient got the same population prior whatever his
genome said. Implemented, cited, tested, never passed in.

Two properties are pinned here, and the second matters more than the first:

* A measured blocker reaches the engine and stops the killing.
* The ABSENCE of a blocker reaches nothing. It used to set 1.0 -- every
  cancer cell killable by androgen withdrawal -- which is the most
  flattering value the parameter can take and which nothing sources.
  Westin classified 6 of 18 TUMOURS and their apoptotic index rose by
  about one percentage point, not to 100%. Two routes reached that 1.0 on
  an absence rather than a measurement: Bcl-2 and c-myc are read as
  OVER-EXPRESSION, which no coding variant evidences, and a truncating
  TP53 is IHC-negative, so a functionally dead p53 scored as maximally
  castration-sensitive.

The deliberate narrowness of the patient-path rule is pinned too. It
reads TP53 missense only, off the reference-validated ``mutations`` list,
and NOT off ``cancer_driver_mutations`` -- because
``variant_annotator`` sets ``is_cancer_driver`` on gene-symbol
membership with no coding check, so the synthetic prostate demo's
SYNONYMOUS ``MYC p.S99S`` carries ``is_cancer_driver=True``. A gate
reading that list declares a tumour castration-resistant on a silent
substitution.
"""

from __future__ import annotations

import contextlib
import io
from types import SimpleNamespace as N

import numpy as np
import pytest

pytest.importorskip("scipy")

from cognisom.dashboard.patient_engine import (        # noqa: E402
    PATIENT_CASTRATION_BLOCKER_GENES, engine_inputs)
from cognisom.dashboard.sim_request import describe_subject  # noqa: E402


def _variant(gene, change, consequence="missense"):
    return N(gene=gene, protein_change=change, consequence=consequence)


def _patient(variants, drivers=()):
    return N(patient_id="TEST", hla_alleles=["HLA-A*02:01"],
             hla_is_patient_specific=True, hla_typing_method="optitype",
             coding_variants=list(variants),
             cancer_driver_mutations=list(drivers))


def _cellular(patient):
    with contextlib.redirect_stdout(io.StringIO()):
        return engine_inputs(patient).module_configs()["cellular"]


# ── a measured blocker speaks ──────────────────────────────────────


def test_a_tp53_missense_blocks_castration_apoptosis():
    """R248W is a DNA-contact mutant; IHC sees the stabilised protein."""
    cfg = _cellular(_patient([_variant("TP53", "p.R248W")]))
    assert cfg["ar_dependent_fraction"] == 0.0


def test_the_blocker_is_reported_by_label_not_just_counted():
    with contextlib.redirect_stdout(io.StringIO()):
        inputs = engine_inputs(_patient([_variant("TP53", "p.R248W"),
                                         _variant("PTEN", "p.R130Q")]))
    assert inputs.castration_apoptosis_blockers() == ["TP53_R248W"]
    assert "castration_apoptosis_blockers" in inputs.summary()


# ── an absence does NOT ────────────────────────────────────────────


def test_no_blocker_leaves_the_key_absent_rather_than_asserting_1_0():
    """The regression this file exists for.

    Setting 1.0 here would mean every cancer cell dies of androgen
    withdrawal, inferred from the mere absence of a point mutation in a
    panel that cannot see amplification or over-expression at all.
    """
    cfg = _cellular(_patient([_variant("PTEN", "p.R130Q"),
                              _variant("BRCA2", "p.N289H")]))
    assert "ar_dependent_fraction" not in cfg, (
        "a tumour with no blocker FOUND must keep the labelled population "
        "prior, not be declared wholly castration-sensitive")


def test_a_patient_with_no_variants_at_all_keeps_the_prior():
    assert "ar_dependent_fraction" not in _cellular(_patient([]))


def test_a_truncating_tp53_keeps_the_prior_and_does_not_fall_through_to_1_0():
    """The case the old `else 1.0` inverted.

    A nonsense TP53 is functionally dead but IHC-NEGATIVE, so Westin's
    binary would have scored it with the responders. This path declines
    to call it either way -- no study measures castration apoptosis in
    truncating-TP53 human tumours. Declining is only honest because the
    fall-through no longer awards it the maximum.
    """
    cfg = _cellular(_patient([_variant("TP53", "p.R213*", "nonsense")]))
    assert "ar_dependent_fraction" not in cfg


# ── the narrowness is deliberate, and pinned ───────────────────────


def test_a_synonymous_variant_in_a_blocker_gene_does_not_count():
    """The synthetic prostate demo's real MYC p.S99S case.

    `variant_annotator` marks it is_cancer_driver=True on gene-symbol
    membership alone, with no coding check, so any gate built on
    cancer_driver_mutations flips on a silent substitution.
    """
    silent = _variant("MYC", "p.S99S", "synonymous")
    cfg = _cellular(_patient([silent], drivers=[silent]))
    assert "ar_dependent_fraction" not in cfg


def test_bcl2_and_myc_cannot_be_read_from_a_coding_variant():
    """Westin read both as OVER-EXPRESSION, which a point mutation is not.

    PatientProfile carries no copy-number and no expression field, so
    these two arms are unreachable from a genome by construction. BCL2 is
    not even in CANCER_DRIVER_GENES or the entity library.
    """
    for gene, change in (("BCL2", "p.W30*"), ("MYC", "p.Q321E")):
        cfg = _cellular(_patient([_variant(gene, change)]))
        assert "ar_dependent_fraction" not in cfg, (
            f"a {gene} coding variant is no evidence of over-expression")


def test_the_patient_rule_cannot_drift_from_the_bridge_s_gene_set():
    """One vocabulary. The patient path may be STRICTER, never broader."""
    from cognisom.workflow.parameter_bridge import CASTRATION_APOPTOSIS_BLOCKERS
    assert PATIENT_CASTRATION_BLOCKER_GENES <= CASTRATION_APOPTOSIS_BLOCKERS
    assert PATIENT_CASTRATION_BLOCKER_GENES, "an empty rule would be a silent no-op"


# ── the page says which of the two it is ───────────────────────────


def test_the_page_states_a_blocker_and_does_not_imply_a_negative_result():
    with contextlib.redirect_stdout(io.StringIO()):
        blocked = describe_subject(_patient([_variant("TP53", "p.R248W")]))
        clear = describe_subject(_patient([_variant("PTEN", "p.R130Q")]))
    assert blocked.castration_blockers == ["TP53_R248W"]
    assert "not kill" in blocked.castration_note
    # The important half: silence must not read as "this tumour responds".
    assert clear.castration_blockers == []
    assert clear.castration_note, "an empty note would let silence imply a result"
    assert "not the same as finding none" in clear.castration_note
    assert "prior" in clear.castration_note


def test_a_run_about_nobody_makes_no_castration_claim():
    assert describe_subject(None).castration_note == ""


# ── and the shipped prostate demo exercises it ─────────────────────


def test_the_synthetic_prostate_demo_is_a_blocked_tumour():
    """Pins the SHIPPED behaviour, so swapping the demo callset fails here.

    app.py puts this profile in session state and _pages/3_simulation.py
    hands it straight to EngineRunner(patient=...), so this is a live
    path, not a fixture.
    """
    from cognisom.genomics.patient_profile import PatientProfileBuilder
    from cognisom.genomics.synthetic_vcf import get_synthetic_vcf
    with contextlib.redirect_stdout(io.StringIO()):
        profile = PatientProfileBuilder().from_vcf_text(
            get_synthetic_vcf(), "COGNISOM-DEMO-001")
        inputs = engine_inputs(profile)
    assert inputs.castration_apoptosis_blockers() == ["TP53_R248W", "TP53_R175H"]
    assert inputs.module_configs()["cellular"]["ar_dependent_fraction"] == 0.0


MODS = {"cellular": True, "spatial": True, "vascular": True, "ar_signaling": True,
        "immune": False, "lymphatic": False, "molecular": False, "epigenetic": False,
        "circadian": False, "morphogen": False, "cell_mechanics": False}


@pytest.mark.timeout(400)
@pytest.mark.slow
def test_the_genome_reaches_cell_death_in_a_real_run():
    """End to end: profile in, no override, androgen-withdrawal deaths out.

    The sibling test proves the ENGINE honours the config by passing
    `overrides=`. This one passes only a patient, which is the link that
    did not exist. Properties, not magnitudes: the blocked tumour must
    take NO androgen-withdrawal death and mark NO cell ar_dependent,
    while the engine's own default still marks some.

    Measured for scale, 72 h ring seed 11: blocked gives n_cancer 44,
    0 ar_dependent, 0 withdrawal deaths; the SU2C demo (no blocker, so
    the 1/3 prior) gives 42, 14 and 1. The separation is real and SMALL
    at this geometry -- it is a link, not a headline.
    """
    from cognisom.dashboard.engine_runner import EngineRunner
    from cognisom.genomics.patient_profile import PatientProfileBuilder
    from cognisom.genomics.synthetic_vcf import get_synthetic_vcf

    np.random.seed(11)
    with contextlib.redirect_stdout(io.StringIO()):
        profile = PatientProfileBuilder().from_vcf_text(
            get_synthetic_vcf(), "COGNISOM-DEMO-001")
        runner = EngineRunner(tissue="ring", dt=0.05, duration=72.0,
                              scenario="Androgen Deprivation",
                              modules_enabled=MODS, patient=profile)
        runner.build()
        runner.run()
    state = runner.engine.modules["cellular"].get_state()
    assert state["n_ar_dependent"] == 0, (
        "a TP53-mutant tumour must have no androgen-dependent cells")
    assert state["androgen_withdrawal_deaths"] == 0
    assert state["n_cancer"] > 0, "the tumour should still be there"
    # It still SLOWS: the proliferation gate applies to every cancer
    # cell, blocker or not. 10 cells at a 12 h doubling would be 640.
    assert state["n_cancer"] < 100, "castration must still slow it"
