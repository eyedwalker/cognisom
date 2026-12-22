"""On an F877L receptor enzalutamide drives the tumour, and now it does.

The bridge already knew that enzalutamide is an agonist on AR F876L/F877L
-- Joseph 2013 (PMID 23779130) -- and it used that knowledge to SKIP the
blockade. Skipping is safe and wrong: the drug does not do nothing to
this patient, it activates the receptor it was prescribed to block, so a
skipped drug simulates a treated man as an untreated one and understates
the harm. Rising PSA on treatment is precisely the clinical picture of
enzalutamide resistance, and a model that reports an untreated tumour
cannot show it.

HOW MUCH it activates is MEASURED: Balbas et al., eLife 2013;2:e00499
(PMID 23580326, open access, read in full). One AR-dependent EGFP
reporter in LNCaP-Pb.PSE.EGFP, geometric-mean fluorescence, with the two
vehicle baselines matching each other within 1% so the rows compare
directly:

    AR          vehicle   enzalutamide   DHT
    wild type     348         66.4       1554
    F876L         345       1,051        1699

So 66.4/348 = 0.191 of baseline on the wild-type receptor and
1051/345 = 3.05 on F876L. It is PARTIAL agonism -- 1051/1699 is 62% of
what DHT itself reaches in the same assay -- so this must not be modelled
as "enzalutamide becomes androgen". The same paper's CV1 luciferase assay
gives ~50-fold induction; the reporter figures are used because they
carry a matched untreated baseline, which is what a ratio to untreated
has to be measured against.

AND GROWTH DOES NOT ACCELERATE. This is the part a plausible "fix" would
get wrong. Balbas's F876L xenografts on enzalutamide "grew with kinetics
roughly equivalent to either vehicle treatment arm" -- rescue to
baseline, not acceleration. The engine reproduces that because its AR
coupling is deliberately one-sided: ``cellular_module`` only divides the
division time when signalling falls BELOW ``AR_INTACT_ABOVE``, so
super-physiological AR drive leaves the cycle alone. That asymmetry
looks like an oversight and is the measured biology; the test below
exists so nobody symmetrises it.

The reporter and the growth rate are different quantities. PSA triples
while the tumour grows like the untreated arm, and that separation is
the finding. "Like", not "identically to": every growth number in
Balbas is a bulk population readout -- wells, ATP luminescence, caliper
volumes -- and the paper's own word is "roughly".
"""

from __future__ import annotations

import contextlib
import io
import os

import numpy as np
import pytest

pytest.importorskip("scipy")

from cognisom.library.models import SimulationScenario  # noqa: E402
from cognisom.modules.cellular_module import AR_INTACT_ABOVE  # noqa: E402
from cognisom.workflow import parameter_bridge as pb  # noqa: E402


# ── the measured number, pinned beside the claim it came from ─────


def test_the_activation_is_the_balbas_ratio_and_is_partial():
    """3.05 is 1051/345, and 1051 is 62% of the DHT maximum."""
    f876l_enza, f876l_vehicle, f876l_dht = 1051.0, 345.0, 1699.0
    wt_enza, wt_vehicle = 66.4, 348.0

    assert pb.AR_AGONIST_TRANSCRIPTIONAL_ACTIVITY == pytest.approx(
        f876l_enza / f876l_vehicle, abs=0.01), (
        "the stored activity must be the ratio it is sourced to, "
        "re-measure from Balbas 2013 Figure 2, do not re-pin")
    # Partial, not full: it must sit strictly between "no effect" and
    # "as good as androgen".
    full_agonist = f876l_dht / f876l_vehicle
    assert 1.0 < pb.AR_AGONIST_TRANSCRIPTIONAL_ACTIVITY < full_agonist
    assert f876l_enza / f876l_dht == pytest.approx(0.62, abs=0.01)
    # The vehicle arms are what make the two rows comparable at all.
    assert abs(f876l_vehicle / wt_vehicle - 1.0) < 0.01
    # And the direction reverses between the two receptors: the same drug
    # suppresses one fivefold and activates the other threefold.
    assert wt_enza / wt_vehicle < 1.0 < f876l_enza / f876l_vehicle
    assert "23580326" in pb.AR_AGONIST_ACTIVITY_SOURCE


def test_the_source_string_names_a_measurement_not_a_mechanism():
    source = pb.AR_AGONIST_ACTIVITY_SOURCE
    assert "Balbas" in source and "reporter" in source
    assert "1051" in source and "345" in source, (
        "the source must carry the numbers the ratio is computed from, "
        "so a reader can check it without the paper")


# ── the module: the default is bit-identical ──────────────────────


def _module(**config):
    from cognisom.modules.ar_signaling_module import ARSignalingModule
    with contextlib.redirect_stdout(io.StringIO()):
        mod = ARSignalingModule(config)
        mod.initialize()
    return mod


def test_an_untreated_module_has_an_activity_of_exactly_one():
    assert _module().transcriptional_activity == 1.0


def test_the_activity_defaults_to_one_minus_the_block():
    """Every run that predates the agonist path is bit-identical.

    The factor is new, so it has to reduce to the old expression
    exactly -- not approximately -- for any block, or the whole existing
    suite of castration and anti-androgen pins would have moved.
    """
    for block in (0.0, 0.1, 0.5, 0.9, 1.0):
        mod = _module(ar_transcriptional_block=block)
        assert mod.transcriptional_activity == 1.0 - block, block


def test_an_explicit_activity_wins_over_the_block():
    mod = _module(ar_transcriptional_block=0.9,
                  ar_transcriptional_activity=3.05)
    assert mod.transcriptional_activity == 3.05, (
        "the agonist case is not a negative blockade; the factor is set "
        "directly and must not be re-derived from the block")


# ── the module: the ceiling rises only for an agonist ─────────────


def _eugonadal_cell(mod):
    """One cell sitting exactly at the untreated eugonadal steady state.

    ``add_cell`` with no state seeds precisely ``eugonadal_state``, so the
    complex equals its own reference and the fraction is the activity
    factor alone -- no integration, no drift, nothing else in the number.
    """
    mod.add_cell(1)
    return 1


def test_a_suppressed_cell_still_cannot_exceed_one():
    mod = _module(ar_transcriptional_block=0.9)
    cell = _eugonadal_cell(mod)
    frac = mod.signalling_fraction(cell)
    assert frac == pytest.approx(0.1, rel=1e-3), frac
    assert 0.0 <= frac <= 1.0


def test_only_an_agonist_reads_above_one():
    """The ceiling was a hard 1.0, which would have discarded the effect."""
    untreated = _module()
    assert untreated.signalling_fraction(_eugonadal_cell(untreated)) <= 1.0

    agonist = _module(ar_transcriptional_activity=3.05)
    frac = agonist.signalling_fraction(_eugonadal_cell(agonist))
    assert frac == pytest.approx(3.05, rel=1e-3), frac
    assert frac > 1.0, (
        "a hard 1.0 ceiling reports a treated patient as untreated and "
        "silently discards the entire agonist effect")


def test_the_fraction_is_still_clamped_at_the_activity():
    """Above 1 is allowed; unbounded is not."""
    mod = _module(ar_transcriptional_activity=3.05)
    _eugonadal_cell(mod)
    # A second cell whose complex is a hundred times its reference: the
    # fraction must stop at the activity factor, not run away with it.
    hundredfold = np.array(mod.eugonadal_state, dtype=float)
    hundredfold[mod._i["AR_DHT"]] *= 100.0
    mod.add_cell(2, state=hundredfold)
    assert mod.signalling_fraction(2) == pytest.approx(3.05, rel=1e-6)
    # and the floor is untouched
    floor = np.array(mod.eugonadal_state, dtype=float)
    floor[mod._i["AR_DHT"]] = -1.0
    mod.add_cell(3, state=floor)
    assert mod.signalling_fraction(3) == 0.0


# ── the bridge applies activation, not a blockade ─────────────────


@pytest.fixture(scope="module")
def store():
    from cognisom.library.store import EntityStore
    with contextlib.redirect_stdout(io.StringIO()):
        return EntityStore()


def _ids(store, kind, *names):
    out = []
    for name in names:
        ent = store.find_entity_by_name(name, kind)
        assert ent is not None, f"{kind} {name!r} not in the library"
        out.append(ent.entity_id)
    return out


def _scenario(store, drugs=(), variants=()):
    return SimulationScenario(
        name="t", display_name="t", scenario_type="drug_response",
        drug_ids=_ids(store, "drug", *drugs),
        tags=["drug_response"] + [f"variant:{v}" for v in variants])


def test_the_bridge_applies_the_measured_activation(store):
    bridge = pb.ParameterBridge(store)
    cfg = bridge.resolve_scenario(
        _scenario(store, drugs=("Enzalutamide",), variants=("AR:F877L",)),
        include_defaults=False)
    assert (cfg["ar_signaling"]["ar_transcriptional_activity"]
            == pb.AR_AGONIST_TRANSCRIPTIONAL_ACTIVITY)
    # and NOT as a blockade, which would cancel it
    assert "ar_transcriptional_block" not in cfg["ar_signaling"]
    assert "k_bind" not in cfg.get("ode", {})
    assert "division_time_cancer" not in cfg.get("cellular", {})


def test_the_run_says_what_it_did_and_why(store):
    bridge = pb.ParameterBridge(store)
    bridge.resolve_scenario(
        _scenario(store, drugs=("Enzalutamide",), variants=("AR:F877L",)),
        include_defaults=False)
    assert len(bridge.last_notes) == 1
    note = bridge.last_notes[0]
    for expected in ("AGONIST", "F877L", "3.05", "NOT as a blockade",
                     "23580326"):
        assert expected in note, (expected, note)


def test_a_wild_type_receptor_is_still_blocked(store):
    """The reversal is specific to the variant, not to the drug."""
    bridge = pb.ParameterBridge(store)
    cfg = bridge.resolve_scenario(
        _scenario(store, drugs=("Enzalutamide",), variants=("TP53:R175H",)),
        include_defaults=False)
    assert "ar_transcriptional_activity" not in cfg.get("ar_signaling", {})
    assert cfg["ar_signaling"]["ar_transcriptional_block"] == 0.9
    assert bridge.last_notes == []


def test_darolutamide_still_blocks_the_f876l_receptor(store):
    """Agonism is drug-specific, and this is the actionable case.

    Moilanen et al. 2015, Sci Rep 5:12007 (PMID 26137992, open access,
    read in full): in U2-OS transactivation assays "the F876L
    substitution in AR switched enzalutamide and ARN-509 from
    antagonists to agonists", while "only ODM-201 and its main
    metabolite ORM-15341 functioned as full antagonists for all tested
    mutant ARs". ODM-201 is darolutamide.

    So the reversal is a property of the bisaryl-thiohydantoins, not of
    AR blockade -- and the model that turned every anti-androgen into an
    agonist on this receptor would be easier to write, would be wrong,
    and would destroy the one clinically useful thing this path can say:
    that there is a drug this patient can still be given.
    """
    bridge = pb.ParameterBridge(store)
    cfg = bridge.resolve_scenario(
        _scenario(store, drugs=("Darolutamide",), variants=("AR:F876L",)),
        include_defaults=False)
    assert "ar_transcriptional_activity" not in cfg.get("ar_signaling", {})
    assert cfg["ar_signaling"]["ar_transcriptional_block"] == 0.9, (
        "darolutamide is a FULL antagonist on F876L and must still be "
        "applied as a blockade")
    assert bridge.last_notes == []


def test_apalutamide_reverses_on_f876l_the_same_way(store):
    """Same mutation, same switch -- Joseph 2013, confirmed by Moilanen."""
    bridge = pb.ParameterBridge(store)
    cfg = bridge.resolve_scenario(
        _scenario(store, drugs=("Apalutamide",), variants=("AR:F876L",)),
        include_defaults=False)
    assert (cfg["ar_signaling"]["ar_transcriptional_activity"]
            == pb.AR_AGONIST_TRANSCRIPTIONAL_ACTIVITY)
    assert "ar_transcriptional_block" not in cfg["ar_signaling"]


# ── and the engine does what the papers measured ──────────────────


MODS = {"cellular": True, "spatial": True, "vascular": True,
        "ar_signaling": True, "immune": False, "lymphatic": False,
        "molecular": False, "epigenetic": False, "circadian": False,
        "morphogen": False, "cell_mechanics": False}

#: 48 h, ring, seed 11, immune off. Re-measure, do not re-pin: these are
#: the numbers the claims above are made of.
#:
#: RE-MEASURED 2026-12-06, when the AR drive spread came on by default.
#: Only `signalling` moved, and only because it is a MEAN of a quantity
#: that is now spread. Each arm's mean rises by the SAMPLE mean of the
#: drive multiplier over that arm's own cells, which is not the same
#: number in each: 0.9995 -> 1.0586 and 3.0485 -> 3.2287 are both a
#: factor of 1.0591, because those two arms hold 160 cells and the same
#: id set, while 0.1000 -> 0.1008 is a factor of only 1.0080, because
#: the wild-type arm is down to 10 cells and ten draws come nowhere
#: near the asymptotic exp(sigma^2/2) = 1.0595. Do not "correct" the
#: wild-type figure to 0.1060 on the strength of that asymptote.
#:
#: `psa` and `cancer` are unmoved to every digit pinned here, which is
#: the result worth noticing: the spread reaches the reported mean and
#: reaches neither the clinical readout nor the division count.
#:
#: RE-MEASURED 2026-12-21, when the tumour started losing two thirds of
#: what it makes (CANCER_CELL_LOSS_FACTOR; Steel's cell loss factor, see
#: test_the_tumour_loses_what_it_makes.py). The two arms that GROW went
#: 160 -> 28: 56 cancer divisions against 38 cells lost, a realized
#: F of 0.679 against the 0.667 asked for. The two arms the drug holds
#: at their seed of 10 are UNMOVED TO THE DIGIT, and that is not luck --
#: the hazard is F times the realized BIRTH rate, so an arm that never
#: divides has no loss term at all. A drug that stops division stops
#: turnover with it, which is what makes the suppressed arms still
#: comparable with the measurements they were pinned to.
#:
#: `signalling` moved again, and only in the arms whose cell count did:
#: it is a mean over the arm's own cells, so the sample mean of the
#: lognormal drive multiplier is now drawn over 28 ids instead of 160.
#: Untreated and F877L both move by a factor of 1.0330 (0.9995 ->
#: 1.0325 and 3.0485 -> 3.1490), the same factor, because they still
#: share an id set. The wild-type arm's 0.1008 does not move, because
#: its ten ids did not.
SHIPPED_48H = {
    "untreated":  {"signalling": 1.0325, "psa": 0.9997, "cancer": 28},
    "wild_type":  {"signalling": 0.1008, "psa": 0.1001, "cancer": 10},
    "f877l":      {"signalling": 3.1490, "psa": 3.0490, "cancer": 28},
}


def _run(scenario, hours, overrides=None, seed=11):
    from cognisom.dashboard.engine_runner import EngineRunner
    np.random.seed(seed)
    runner = EngineRunner(tissue="ring", dt=0.05, duration=hours,
                          scenario=scenario, modules_enabled=MODS,
                          overrides=overrides)
    with contextlib.redirect_stdout(io.StringIO()):
        runner.build()
        runner.run()
    return runner


def _arms(hours=48.0, extra=None):
    base = dict(extra or {})

    def over(ar):
        cfg = {k: dict(v) for k, v in base.items()}
        cfg["ar_signaling"] = ar
        return cfg

    return (
        _run("Baseline", hours, base or None),
        _run("Baseline", hours, over({"ar_transcriptional_block": 0.9})),
        _run("Baseline", hours,
             over({"ar_transcriptional_activity":
                   pb.AR_AGONIST_TRANSCRIPTIONAL_ACTIVITY})),
    )


def _cancer(runner):
    return runner.engine.modules["cellular"].get_state()["n_cancer"]


def _signalling(runner):
    ar = runner.engine.modules["ar_signaling"]
    return float(np.mean([ar.signalling_fraction(c) for c in ar.ids]))


@pytest.fixture(scope="module")
def three_arms():
    return _arms()


@pytest.mark.slow
@pytest.mark.timeout(600)   # three 48 h arms
def test_the_same_drug_suppresses_one_receptor_and_drives_the_other(
        three_arms):
    untreated, wild_type, f877l = three_arms
    s_u, s_w, s_f = (_signalling(r) for r in three_arms)
    assert s_w < s_u < s_f, (s_w, s_u, s_f)
    assert s_u == pytest.approx(SHIPPED_48H["untreated"]["signalling"],
                                rel=0.02)
    assert s_w == pytest.approx(SHIPPED_48H["wild_type"]["signalling"],
                                rel=0.02)
    assert s_f == pytest.approx(SHIPPED_48H["f877l"]["signalling"], rel=0.02)

    # The agonist arm is the only one the old 1.0 ceiling would have
    # hidden, and it is still the only one above eugonadal. Stated on
    # the MEDIAN for the untreated arm, not the mean: drive is a
    # lognormal with median 1, whose MEAN is exp(sigma^2/2) = 1.0595,
    # so `s_u <= 1.0` used to hold and now cannot. The arm still sits
    # at eugonadal -- half its cells above, half below -- and asserting
    # that on a mean was reading a skewed distribution as a symmetric
    # one.
    assert s_f > 1.0
    med_u = float(np.median([
        ar_sig for ar_sig in
        (untreated.engine.modules["ar_signaling"].signalling_fraction(c)
         for c in untreated.engine.modules["ar_signaling"].ids)
        if ar_sig is not None]))
    assert med_u == pytest.approx(1.0, abs=0.02), med_u
    assert s_u > med_u, (
        "the mean must sit above the median for a lognormal spread; if "
        "it does not, the drive multiplier is no longer lognormal")


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_the_arm_mean_no_longer_stands_for_a_cell_but_suppression_does(
        three_arms):
    """It was the other way round until 2026-12-06, and the flip is the
    whole point of this test.

    This used to assert that an arm mean WAS a fair summary of every
    cell in it, measured true to one part in ten thousand, with a note
    that it "should fail first" if the engine ever gained real
    cell-to-cell AR variation. It gained it, and this failed first,
    exactly as written. Absolute signalling now spans about 1.24 across
    an untreated arm.

    So the guard inverts rather than relaxes. What makes the
    assertions in this file sound is no longer that arms are uniform in
    absolute signalling -- they are not -- but that both AR couplings
    read SUPPRESSION, which IS uniform within an arm because it is
    what treatment did and treatment is an arm-level fact. The mean of
    the quantity nothing reads is allowed to spread; the quantity the
    gate reads must not.
    """
    for name, runner in zip(("untreated", "wild_type", "f877l"), three_arms):
        ar = runner.engine.modules["ar_signaling"]
        cel = runner.engine.modules["cellular"]
        sig = np.asarray([ar.signalling_fraction(c) for c in ar.ids],
                         dtype=float)
        sup = np.asarray([v for v in (cel._ar_suppression(c) for c in ar.ids)
                          if v is not None], dtype=float)
        assert sig.size and sup.size, f"{name}: nothing measured"

        # REPORTED signalling spreads, and that is the sourced feature
        assert float(sig.max() - sig.min()) > 0.05 * float(np.mean(sig)), (
            f"{name}: absolute signalling is uniform again, so the AR "
            "drive spread has been turned off -- see "
            "test_cells_can_differ_in_their_ar_drive")

        # what the GATE reads does not, to the AR solver's noise floor.
        # RELATIVE: the floor is ~1.05e-3 of the arm's own level in all
        # three arms, and those levels span 0.10 to 3.05, so an
        # absolute bound would be 30x tighter on one arm than another.
        rel = float(sup.max() - sup.min()) / float(np.mean(sup))
        assert rel < 3e-3, (
            f"{name}: suppression spans {rel:.3e} of its mean across "
            "cells. It is an arm-level quantity, so an arm mean may "
            "stand in for a cell -- if this fails, every assertion in "
            "this file that reads a mean as per-cell has weakened, and "
            "the agonist arm will be outgrowing vehicle")

        # and every cell of these two arms is above the band, which is
        # the per-cell form of the claim the counts rest on
        if name in ("untreated", "f877l"):
            assert sup.min() >= AR_INTACT_ABOVE, (name, float(sup.min()))


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_psa_rises_on_treatment_which_is_the_clinical_picture(three_arms):
    """The reporter is what the clinic follows, and it goes the wrong way."""
    def psa(runner):
        return runner.engine.modules["ar_signaling"].get_state()[
            "psa_relative_to_eugonadal"]

    psa_u, psa_w, psa_f = (psa(r) for r in three_arms)
    assert psa_w < psa_u < psa_f, (psa_w, psa_u, psa_f)
    assert psa_f / psa_u == pytest.approx(
        pb.AR_AGONIST_TRANSCRIPTIONAL_ACTIVITY, rel=0.02), (
        "PSA relative to untreated must equal the activation factor; the "
        "two are computed by different routes and have to agree")
    assert psa_u == pytest.approx(SHIPPED_48H["untreated"]["psa"], rel=0.02)
    assert psa_w == pytest.approx(SHIPPED_48H["wild_type"]["psa"], rel=0.02)
    assert psa_f == pytest.approx(SHIPPED_48H["f877l"]["psa"], rel=0.02)


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_growth_is_rescued_to_the_untreated_arm_and_does_not_exceed_it(
        three_arms):
    """Balbas: "roughly equivalent to either vehicle treatment arm".

    ROUGHLY is the paper's word and it is load-bearing; the companion
    test below holds the part that is exact, and says why.

    DO NOT make the AR/division coupling symmetric. It is one-sided on
    purpose: ``cellular_module`` scales the division time only when
    signalling falls below AR_INTACT_ABOVE, so 3.05 leaves the cycle
    untouched. Symmetrising it would make the tumour grow three times
    faster than vehicle and would contradict the paper this activation
    factor is sourced to. The reporter triples; the growth rate does
    not. They are different quantities.
    """
    untreated, wild_type, f877l = three_arms
    n_u, n_w, n_f = (_cancer(r) for r in three_arms)

    # The drug works on the wild-type receptor. Stated as "it holds the
    # tumour at the seed it started from while vehicle grows", which is
    # what the arms show, rather than as a fold-ratio: vehicle used to
    # reach 16x its seed and now reaches 2.8x, because two thirds of
    # what it makes is lost to turnover, so `n_w < n_u / 4` asked the
    # suppressed arm to beat a bar the vehicle arm no longer clears.
    assert n_w <= SHIPPED_48H["wild_type"]["cancer"], (n_w, n_u)
    assert n_u > n_w, (n_w, n_u)

    # and its effect is ABOLISHED on this one. The rescue fraction is
    # the quantity Figure 2D/F shows: on drug, the mutant arm tracks
    # vehicle while the wild-type arm stays flat. Measured 1.000 at
    # sigma 0 -- re-measure, do not re-pin.
    rescue = (n_f - n_w) / (n_u - n_w)
    assert rescue >= 0.95, (
        f"rescue {rescue:.3f} (n_u={n_u} n_w={n_w} n_f={n_f}): Balbas's "
        "F876L arm on enzalutamide tracks vehicle, not the suppressed arm")

    # NOT acceleration, and this is the bound that carries the claim.
    # The 10% is an ESTIMATE -- Balbas reports no error bar for Figure
    # 2F -- standing for "roughly equivalent" read off a weekly caliper.
    # It is deliberately far tighter than the thing it guards against:
    # symmetrising the gate would put this arm at 3.05x vehicle, not a
    # few percent over. A failure in the 1.1-1.4 band means something
    # subtler, and the likeliest cause is a population-rate correction
    # applied to an arm that was never slowed -- see
    # ar_drive_rate_correction.
    assert n_f <= 1.10 * n_u, (
        f"n_f={n_f} vs vehicle n_u={n_u} ({n_f / n_u:.3f}x): Balbas 2013 "
        "measured growth equivalent to vehicle, not faster")


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_the_two_arms_coincide_exactly_and_the_spread_does_not_move_it(
        three_arms):
    """The exact equality is a property of the CODE, so it is asserted
    as one -- separately from the paper's claim above.

    Balbas's words are "roughly equivalent", and everything behind them
    is a bulk population readout: Figure 2D/E is "the viable cell
    fraction ... at the indicated time points" over n = 3 wells, the
    CWR22Pc supplements are CellTiter-Glo ATP luminescence, and Figure
    2F is caliper volume (l x w x d) read weekly on 11-16 tumours per
    group. The paper contains no single-cell division measurement and
    no proliferation-assay method section at all, so it cannot speak to
    two cell counts landing on the same integer. The test above asserts
    what the paper can support; this one asserts why the engine does
    better than that.

    It holds because both AR couplings read SUPPRESSION, which divides
    each cell's own drive out. Every cell in both arms is therefore at
    or above ``AR_INTACT_ABOVE`` -- 1.0 untreated, 3.05 on the agonist
    -- so neither arm takes the slowdown branch, neither draws from the
    shared RNG stream, and the counts coincide.

    AND IT NO LONGER DEPENDS ON ``ar_drive_sigma``, which is the point
    of the rekeying. This assertion was briefly conditioned on sigma 0,
    because while division read absolute signalling the spread put 44%
    of untreated founders below the band and the agonist arm outgrew
    vehicle by 33%. Unconditional again, and a failure here under a
    non-zero sigma means a coupling has gone back to absolute
    signalling.
    """
    untreated, wild_type, f877l = three_arms
    n_u, n_w, n_f = (_cancer(r) for r in three_arms)
    cellular = untreated.engine.modules["cellular"]

    # the spread really is on -- otherwise this proves nothing
    assert cellular.ar_drive_sigma > 0.0, cellular.ar_drive_sigma

    # the MEAN is above the band in both arms, but a mean above it is
    # not every cell above it, so check the quantity the gate reads
    assert _signalling(untreated) >= AR_INTACT_ABOVE
    assert _signalling(f877l) >= AR_INTACT_ABOVE
    for runner in (untreated, f877l):
        mod = runner.engine.modules["cellular"]
        ar = runner.engine.modules["ar_signaling"]
        worst = min((mod._ar_suppression(i) for i in ar.ids
                     if mod._ar_suppression(i) is not None), default=None)
        assert worst is not None and worst >= AR_INTACT_ABOVE, worst

    assert n_f == n_u, (n_f, n_u)
    assert n_f == SHIPPED_48H["f877l"]["cancer"]


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_an_agonist_driven_cell_does_not_die_of_androgen_withdrawal():
    """Every cancer cell AR-dependent, so the hazard can fire at all.

    Measured 48 h, ring, seed 11: the wild-type arm loses cells to
    withdrawal and the agonist arm loses none, because the hazard is
    gated on the same dead band the slowdown is.
    """
    dependent = {"cellular": {"ar_dependent_fraction": 1.0}}
    untreated, wild_type, f877l = _arms(extra=dependent)

    def deaths(runner):
        return runner.engine.modules["cellular"].get_state()[
            "androgen_withdrawal_deaths"]

    assert deaths(wild_type) > 0, (
        "with every cell AR-dependent the suppressed arm must lose some")
    assert deaths(untreated) == 0
    assert deaths(f877l) == 0, (
        "a cell driven above eugonadal AR cannot be dying of androgen "
        "withdrawal")
    cell_f = f877l.engine.modules["cellular"].get_state()
    assert cell_f["n_ar_dependent"] == cell_f["n_cancer"] > 0
