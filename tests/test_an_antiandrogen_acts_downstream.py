"""The anti-androgen class was mechanistically inert, and now is not.

Every anti-androgen in the library -- enzalutamide, apalutamide,
darolutamide, abiraterone -- mapped to one lever: a tenfold cut in
``k_bind``, the AR-DHT association rate. Measured on the system it
reaches, that lever does nothing. The AR-DHT complex is SUPPLY-bound,
not affinity-bound: AR sits at ~4.3e4 nM, so every DHT molecule that
arrives is captured whatever the affinity, and the complex settles at
``DHT_input / k_complex_deg``. Cutting k_bind 100-fold moves it 0.1%
and leaves PSA unchanged to five figures. The only reason the drug
appeared to work was a scripted ``division_time_cancer: 18.0`` sitting
beside it in the same mapping.

The real mechanism is downstream, and the library's own AR entry says
so: enzalutamide "inhibits AR signaling at three levels -- competitively
blocks androgen binding..., inhibits AR nuclear translocation..., and
prevents AR binding to DNA" -- which is what Tran et al. 2009 (Science
324:787, PMID 19359544) characterise for MDV3100. Two of the three act
after the complex has formed. So the drug now blocks the complex's
transcriptional OUTPUT (``ar_transcriptional_block``), which is both
the sourced mechanism and the one that moves anything.

The fraction blocked at therapeutic exposure is an ESTIMATE: the papers
characterise the mechanism, not a number.
"""

from __future__ import annotations

import contextlib
import io
import os

import numpy as np
import pytest

pytest.importorskip("scipy")

MODS = {"cellular": True, "spatial": True, "vascular": True, "ar_signaling": True,
        "immune": False, "lymphatic": False, "molecular": False, "epigenetic": False,
        "circadian": False, "morphogen": False, "cell_mechanics": False}


def _run(scenario, hours, overrides=None, seed=11):
    from cognisom.dashboard.engine_runner import EngineRunner
    np.random.seed(seed)
    runner = EngineRunner(tissue="ring", dt=0.05, duration=hours, scenario=scenario,
                          modules_enabled=MODS, overrides=overrides)
    with contextlib.redirect_stdout(io.StringIO()):
        runner.build()
        runner.run()
    return runner


# ── the lever that does nothing ───────────────────────────────────


def test_cutting_the_binding_rate_does_not_reduce_ar_signalling():
    """Pin the shape of the defect so it cannot come back as a fix."""
    from scipy.integrate import solve_ivp
    from cognisom.genomics.reaction_builder import library_ar_system

    with contextlib.redirect_stdout(io.StringIO()):
        system = library_ar_system()
    rhs = system.get_rhs_func()

    def steady(**over):
        params = dict(system.parameters)
        params.setdefault("DHT_input", params["k_complex_deg"] * 13.7)
        params.update(over)
        sol = solve_ivp(lambda t, y: rhs(t, y, params), (0.0, 4000.0),
                        np.array(system.species_initial, dtype=float),
                        method="LSODA", rtol=1e-9, atol=1e-11)
        assert sol.success
        return dict(zip(system.species_names, sol.y[:, -1]))

    base = steady()
    blocked = steady(k_bind=system.parameters["k_bind"] / 100.0)
    # THE CLAIM: a 100-fold affinity cut moves the complex and PSA by
    # well under 1%, because the complex is supply-bound.
    complex_shift = abs(blocked["AR_DHT"] / base["AR_DHT"] - 1.0)
    psa_shift = abs(blocked["PSA"] / base["PSA"] - 1.0)
    assert complex_shift < 0.01, (
        "a 100-fold affinity cut barely moves the complex: it is supply-bound")
    assert psa_shift < 0.01
    # THE NUMBERS, re-measured 2026-11-24 when k_ar_deg took its sourced
    # value (Gregory 2001: AR t1/2 3 h, where the old literal implied
    # 6.9 h). Faster turnover leaves 2.3x less free AR (43,274 -> 18,729
    # at steady state), so the supply-bound regime is shallower and the
    # sliver the cut removes grew from 0.10% to 0.24% of the complex and
    # from 0.09% to 0.22% of PSA. Still inert against a drug that should
    # abolish signalling. If these move again, the AR excess has changed
    # -- find out why before touching them.
    assert complex_shift == pytest.approx(0.00240, abs=0.0004)
    assert psa_shift == pytest.approx(0.00217, abs=0.0004)
    # and the reason: free DHT rises instead, by the same factor
    assert blocked["DHT"] > 50 * base["DHT"]


# ── the lever that works ──────────────────────────────────────────


@pytest.mark.slow
def test_blocking_transcription_lowers_signalling_without_touching_the_complex():
    treated = _run("Baseline", 24.0, {"ar_signaling": {"ar_transcriptional_block": 0.9}})
    untreated = _run("Baseline", 24.0)
    ar_t = treated.engine.modules["ar_signaling"]
    ar_u = untreated.engine.modules["ar_signaling"]
    # the complex is the same -- the drug is not competing for ligand
    assert (ar_t.get_state()["ar_dht_mean"]
            == pytest.approx(ar_u.get_state()["ar_dht_mean"], rel=0.01))
    # the signalling the cell acts on is a tenth of it
    sig_t = np.mean([ar_t.signalling_fraction(c) for c in ar_t.ids])
    sig_u = np.mean([ar_u.signalling_fraction(c) for c in ar_u.ids])
    assert sig_t == pytest.approx(0.1 * sig_u, rel=0.05)


@pytest.mark.slow
def test_the_drug_lowers_psa_further_than_castration_does():
    """Both now lower PSA, and the drug lowers it more.

    This test used to assert that castration CANNOT lower PSA -- true
    only while K_psa came from an in-vitro naked-DNA affinity and left
    the induction term saturated. With the Km sourced to the in-cell
    apparent Kd (PMID 26657626) castration drops PSA to about 0.62 at
    24 h, heading for 0.27 at steady state, which is what a 4x fall in
    tissue androgen through an unsaturated term should give. The drug,
    acting on transcription directly, reaches 0.11 at 24 h.
    """
    castrate = _run("Androgen Deprivation", 24.0)
    drug = _run("Baseline", 24.0, {"ar_signaling": {"ar_transcriptional_block": 0.9}})
    psa_castrate = castrate.engine.modules["ar_signaling"].get_state()["psa_relative_to_eugonadal"]
    psa_drug = drug.engine.modules["ar_signaling"].get_state()["psa_relative_to_eugonadal"]
    assert 0.4 < psa_castrate < 0.8, f"castration alone: {psa_castrate:.3f}"
    assert psa_drug < 0.2, f"anti-androgen: {psa_drug:.3f}"
    assert psa_drug < psa_castrate


@pytest.mark.slow
@pytest.mark.timeout(400)   # three 48 h arms in one test
def test_the_drug_stops_the_tumour_and_the_two_treatments_compose():
    """48 h, immune off. Untreated reaches 28 from a seed of 10; the drug
    holds the tumour at that seed (12 h / 0.1 signalling = a 120 h cycle,
    longer than the run); both together give the deepest suppression of
    signalling.

    The untreated arm reached 160 -- four clean doublings -- until the
    tumour started losing two thirds of what it makes
    (CANCER_CELL_LOSS_FACTOR; see
    test_the_tumour_loses_what_it_makes.py). The drug's arm is unmoved,
    because the loss hazard is F times the REALIZED birth rate and an
    arm that never divides has no loss term: a drug that stops division
    stops turnover with it.
    """
    untreated = _run("Baseline", 48.0)
    drug = _run("Baseline", 48.0, {"ar_signaling": {"ar_transcriptional_block": 0.9}})
    both = _run("Androgen Deprivation", 48.0,
                {"ar_signaling": {"ar_transcriptional_block": 0.9}})

    def cancer(runner):
        return runner.engine.modules["cellular"].get_state()["n_cancer"]

    def signalling(runner):
        ar = runner.engine.modules["ar_signaling"]
        return float(np.mean([ar.signalling_fraction(c) for c in ar.ids]))

    n_untreated, n_drug = cancer(untreated), cancer(drug)
    # The claim: untreated expands, the drug holds the seed. Stated as
    # the two facts rather than as a fold-ratio over a vehicle arm whose
    # own expansion is now set by the loss factor. Measured 28 and 10 --
    # re-measure, do not re-pin.
    assert n_untreated > 2 * 10, (n_untreated, n_drug)
    assert n_drug <= 12, (n_untreated, n_drug)
    assert n_untreated == 28 and n_drug == 10, (n_untreated, n_drug)
    assert signalling(both) < signalling(drug) < signalling(untreated)
    assert signalling(both) < 0.05


@pytest.mark.slow
def test_an_untreated_run_is_untouched_by_the_new_parameter():
    assert _run("Baseline", 24.0).engine.modules["ar_signaling"].transcriptional_block == 0.0


# ── the mapping ───────────────────────────────────────────────────


def test_the_drug_class_now_names_the_mechanism_that_works():
    from cognisom.workflow.parameter_bridge import DRUG_CLASS_PARAM_MAP
    mapping = DRUG_CLASS_PARAM_MAP["anti_androgen"]
    assert mapping["ar_signaling"]["ar_transcriptional_block"] == 0.9
    # the inert lever is still mapped for the legacy ODE path, deliberately
    assert mapping["ode"]["k_bind"] == 10.0


def test_the_scripted_slowdown_does_not_double_count_the_mechanism():
    """With the AR module on, division time is computed from signalling:
    12 h / 0.1 = 120 h, far weaker than the scripted 18 h would be, so
    the scripted value is the one that does not bind. It stays for a run
    with no AR module, where it is the only slowdown there is."""
    from cognisom.workflow.parameter_bridge import DRUG_CLASS_PARAM_MAP
    scripted = DRUG_CLASS_PARAM_MAP["anti_androgen"]["cellular"]["division_time_cancer"]
    block = DRUG_CLASS_PARAM_MAP["anti_androgen"]["ar_signaling"]["ar_transcriptional_block"]
    mechanism = 12.0 / (1.0 - block)
    assert mechanism > scripted, (mechanism, scripted)
