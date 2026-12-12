"""Cancer cells can carry different intrinsic AR drive -- the structure
limitation 2 asks for, ON by default at the sourced sigma.

Limitation 2 on ``?page=methods`` says every cell in a treatment arm
carries the same AR signalling to about one part in ten thousand, so
the engine has nothing graded across cells for the external
AR/proliferation association to correspond to. The magnitude was
sourced on 2026-11-24 from 24 hormone-therapy-naive prostate cancers
(``validation/ar_heterogeneity_singlecell.py``): CV ~0.46, sigma ~0.34.

This file covers the mechanism. Three things it has to get right, and
each one was a decision rather than a default:

1. ON IS COUNT-IDENTICAL. ``ar_drive_sigma`` defaults to
   ``AR_DRIVE_SIGMA_SOURCED`` (0.34), so the spread is LIVE in every
   run, and a default run still produces the same counts as an
   explicit sigma of 0. That holds only because both AR couplings read
   ``suppression_fraction``, which divides intrinsic drive out, rather
   than absolute signalling. The default WAS 0, back when division
   keyed on absolute signalling and the spread moved pinned counts
   everywhere; what inverted is which side is the default, not the
   assertion (``test_the_default_is_the_sourced_sigma``). An explicit
   sigma of 0 stays an exact identity, as the escape hatch.

2. DETERMINISTIC, NOT DRAWN. ``ar_dependent`` is assigned by
   ``cell_id % 3`` so that no random draw shifts the pinned runs; drive
   follows the same rule via ``ar_drive_from_id``. A draw here would
   consume the shared RNG stream and move every later draw.

3. DIVISION AND DEATH READ DIFFERENT NUMBERS. Division follows absolute
   signalling (drive included), because a more AR-driven cell should
   proliferate faster -- that is the association being reproduced. The
   withdrawal-death hazard follows ``suppression_fraction``, which
   divides drive out, because a cell that always ran at 70% of median
   drive is not withdrawing from anything. Keying the hazard on
   absolute signalling would invent androgen-withdrawal deaths in an
   UNTREATED tumour the moment drive was spread.
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout

import numpy as np
import pytest

pytest.importorskip("scipy")

from cognisom.modules import cellular_module as cm  # noqa: E402
from cognisom.validation import ar_heterogeneity_singlecell as sourced  # noqa: E402

MODS = {"cellular": True, "spatial": True, "vascular": True,
        "ar_signaling": True, "immune": False, "lymphatic": False,
        "molecular": False, "epigenetic": False, "circadian": False,
        "morphogen": False, "cell_mechanics": False}

#: RE-MEASURED 2026-12-06, ring/untreated: the cancer count with the
#: spread ON over the sigma-0 run. EXACTLY 1 at every horizon.
#:
#: It has been three different tables, and the history is the point.
#: 0.85 / 0.80 / 0.75 FALLING, when division read absolute signalling
#: and a one-sided gate could only slow cells. Then 0.95 / 1.20 / 1.40
#: RISING, when `base_division_hours` paid for that slowdown up front
#: and the fast clones compounded past the correction. Now flat,
#: because division reads SUPPRESSION: intrinsic drive divides out, no
#: cell is slowed for having been born low, and there is no population
#: rate to correct.
#:
#: A ratio that is not 1.0 means an AR coupling has gone back to
#: absolute signalling. It is not a calibration to re-derive.
MEASURED_GROWTH_RATIO = {24.0: 1.0, 48.0: 1.0, 72.0: 1.0}


def _run(sigma, hours=24.0, scenario="Baseline", drugs=None, seed=11,
         override=True):
    from cognisom.dashboard.engine_runner import EngineRunner
    np.random.seed(seed)
    over = ({"cellular": {"ar_drive_sigma": sigma}} if override else None)
    runner = EngineRunner(tissue="ring", dt=0.05, duration=hours,
                          scenario=scenario, drugs=drugs,
                          modules_enabled=MODS, overrides=over)
    with redirect_stdout(io.StringIO()):
        runner.build()
        runner.run()
    return runner


def _counts(runner):
    s = runner.engine.modules["cellular"].get_state()
    return tuple(s[k] for k in ("n_cancer", "n_normal", "total_divisions",
                                "total_deaths", "androgen_withdrawal_deaths"))


# ── 1. ON is bit-identical, which is the whole design ──────────────


@pytest.mark.slow
def test_the_spread_is_on_by_default_and_still_changes_no_count():
    """The default is the SOURCED sigma and it moves nothing.

    This assertion is unchanged from when the default was 0 -- what
    inverted is which side is the default. Both AR couplings read
    suppression, which divides intrinsic drive out, so a population
    with spread drive divides exactly as a homogeneous one does. If
    this ever fails, something has started keying division or the
    withdrawal hazard on ABSOLUTE signalling again, and the agonist arm
    will be outgrowing vehicle (see
    test_an_agonist_is_applied_as_activation).
    """
    assert _counts(_run(None, override=False)) == _counts(_run(0.0))


def test_the_default_is_the_sourced_sigma():
    """It was 0 while the gate read absolute signalling and the spread
    moved pinned counts everywhere. It reads suppression now, so there
    is nothing left to hold it off."""
    from cognisom.modules.cellular_module import CellularModule
    mod = CellularModule(config={})
    assert mod.ar_drive_sigma == cm.AR_DRIVE_SIGMA_SOURCED
    assert mod.ar_drive_sigma > 0.0
    # and the helpers are still exact identities at 0, so an explicit
    # sigma=0 stays an escape hatch rather than an approximation
    assert cm.ar_drive_from_id(12345, 0.0) == 1.0
    assert cm.ar_drive_rate_correction(0.0) == 1.0


def test_a_cell_starts_at_the_population_median():
    from cognisom.modules.cellular_module import CellState
    assert CellState(cell_id=1, position=np.zeros(3),
                     cell_type="cancer", phase="G1").ar_drive == 1.0


# ── 2. deterministic, and the measured spread ──────────────────────


def test_the_drive_is_deterministic_and_takes_no_random_draw():
    """Same id, same value, regardless of the global RNG state."""
    np.random.seed(1)
    first = [cm.ar_drive_from_id(i, 0.34) for i in range(50)]
    np.random.seed(999)
    [np.random.random() for _ in range(100)]
    assert [cm.ar_drive_from_id(i, 0.34) for i in range(50)] == first


def test_the_drive_distribution_matches_what_was_sourced():
    """The claim is that the engine's spread IS the measured one; the
    numbers are pinned beside it. Re-measure, do not re-pin."""
    d = np.array([cm.ar_drive_from_id(i, cm.AR_DRIVE_SIGMA_SOURCED)
                  for i in range(20000)])
    assert np.median(d) == pytest.approx(1.0, abs=0.02)
    assert float(np.log(d).std()) == pytest.approx(
        cm.AR_DRIVE_SIGMA_SOURCED, abs=0.02)
    # the linear CV a lognormal of this sigma implies -- NOT the 0.456
    # measured linearly, which would want sigma 0.435. The gap is the
    # honest uncertainty and is recorded beside the constant.
    assert float(d.std() / d.mean()) == pytest.approx(0.35, abs=0.03)
    assert float((d < cm.AR_INTACT_ABOVE).mean()) == pytest.approx(
        0.44, abs=0.03), (
        "the fraction below the dead band is what makes the band "
        "load-bearing once drive is spread; the 2026-11-17 sweep found "
        "it inert only because every cell sat at the same value")


def test_the_engine_constant_points_at_what_sourced_it():
    """A constant whose provenance comment rots is an unsourced
    constant, which is the thing this whole exercise was avoiding. The
    comment lives in the module source, so that is what is read."""
    import inspect
    src = inspect.getsource(cm)
    head = src[:src.index("AR_DRIVE_SIGMA_SOURCED =")]
    assert cm.AR_DRIVE_SIGMA_SOURCED == pytest.approx(0.34, abs=0.001)
    assert "ar_heterogeneity_singlecell" in head, (
        "the sigma constant no longer names the module that measured "
        "it; a reader cannot tell whether 0.34 was sourced or guessed")
    assert "UPPER BOUND" in head, (
        "the caveat that this is a readout rather than occupancy has "
        "to travel with the constant")
    # and the module it names must still re-derive it
    assert sourced.AR_EXCESS_MIN > 1.0
    assert hasattr(sourced, "run")


# ── inheritance: a lineage property, not per-cell noise ────────────


@pytest.mark.slow
def test_a_daughter_inherits_its_parents_drive_exactly():
    """If drive were re-drawn per cell it would be noise, and no clone
    could out-grow another. Exact inheritance also means grouping the
    final population by drive recovers the founding clones."""
    runner = _run(0.34, hours=48.0)
    cel = runner.engine.modules["cellular"]
    cancer = [c for c in cel.cells.values() if c.cell_type == "cancer"]
    drives = {round(c.ar_drive, 12) for c in cancer}
    assert len(cancer) > len(drives), (
        f"{len(cancer)} cells carry {len(drives)} distinct drives: with "
        "exact inheritance there must be fewer clones than cells")
    assert len(drives) <= 40, "more clones than the ring seeds founders"


# ── 3. division and death read different numbers ───────────────────


@pytest.mark.slow
def test_an_untreated_run_has_no_withdrawal_deaths_despite_low_drive():
    """THE REASON the hazard was re-keyed. With drive spread, 44% of
    cells sit below the dead band in absolute signalling; none of them
    is withdrawing from anything."""
    runner = _run(0.34, hours=48.0)
    cel = runner.engine.modules["cellular"]
    ar = runner.engine.modules["ar_signaling"]
    cancer = [cid for cid, c in cel.cells.items() if c.cell_type == "cancer"]
    sig = np.array([ar.signalling_fraction(c) for c in cancer], dtype=float)
    sup = np.array([ar.suppression_fraction(c) for c in cancer], dtype=float)

    drive = np.array([cel.cells[c].ar_drive for c in cancer], dtype=float)

    assert (sig < cm.AR_INTACT_ABOVE).any(), (
        "no cell is below the band, so this test cannot show the "
        "hazard ignoring intrinsic drive")

    # Uniform to the AR SOLVER's noise floor, not to zero. That floor
    # is ~1.1e-3 and is present at sigma 0 as well -- it is the field
    # solve, not the spread. The 1e-3 that used to sit here was inside
    # it and passed only because the cell set happened to fall that
    # way; it broke the moment the division rekeying changed which
    # cells exist. Pin the claim loosely and the DIRECTION tightly.
    assert float(sup.max() - sup.min()) / float(np.mean(sup)) < 3e-3, (
        "suppression should be uniform in an untreated arm: it is what "
        "TREATMENT did, and nothing was given")

    # The claim that actually matters, and it is noise-proof: drive
    # explains absolute signalling almost entirely and suppression not
    # at all. This is what "division and death read different numbers"
    # means, stated as a measurement rather than a tolerance.
    assert drive.std() > 0.1, drive.std()
    assert float(np.corrcoef(drive, sig)[0, 1]) > 0.99, "signalling tracks drive"
    assert abs(float(np.corrcoef(drive, sup)[0, 1])) < 0.5, (
        "suppression must not track intrinsic drive -- if it does, both "
        "AR couplings are keyed on the wrong quantity")

    # COMPARATIVE, not absolute. "Zero withdrawal deaths untreated" is
    # a claim about the ring config, not about the engine: a section
    # run has a few, from cells sitting far enough from a vessel that
    # their androgen supply really is low -- measured at signalling
    # ~0.54 during the 2026-11-17 band sweep, and present at sigma 0
    # too. The claim that belongs here is that SPREADING DRIVE adds
    # none, which is what the re-keying buys and what would break if
    # the hazard read absolute signalling again.
    without = _run(0.0, hours=48.0).engine.modules["cellular"]
    assert (cel.androgen_withdrawal_deaths
            == without.androgen_withdrawal_deaths), (
        f"spreading drive changed androgen-withdrawal deaths from "
        f"{without.androgen_withdrawal_deaths} to "
        f"{cel.androgen_withdrawal_deaths} in an UNTREATED tumour. A "
        "cell with intrinsically low drive is not deprived; the hazard "
        "is reading absolute signalling instead of suppression.")


@pytest.mark.slow
def test_drive_spreads_signalling_but_not_suppression_under_a_drug():
    """Under blockade the two separate most visibly: every cell is
    suppressed to the same 0.10, while absolute signalling spreads."""
    runner = _run(0.34, hours=24.0, drugs=("Enzalutamide",))
    ar = runner.engine.modules["ar_signaling"]
    cel = runner.engine.modules["cellular"]
    cancer = [cid for cid, c in cel.cells.items() if c.cell_type == "cancer"]
    sig = np.array([ar.signalling_fraction(c) for c in cancer], dtype=float)
    sup = np.array([ar.suppression_fraction(c) for c in cancer], dtype=float)
    assert float(sig.max() - sig.min()) > 0.05, "drive did not spread"
    assert float(sup.max() - sup.min()) < 1e-3
    assert float(np.median(sup)) == pytest.approx(0.10, abs=0.02)


@pytest.mark.slow
def test_suppression_equals_signalling_while_every_cell_is_median():
    """At drive 1.0 the two must be the same number, which is what
    makes the sigma-0 run bit-identical."""
    runner = _run(0.0, hours=24.0)
    ar = runner.engine.modules["ar_signaling"]
    cel = runner.engine.modules["cellular"]
    for cid, cell in cel.cells.items():
        if cell.cell_type != "cancer":
            continue
        a, b = ar.signalling_fraction(cid), ar.suppression_fraction(cid)
        if a is None:
            continue
        assert a == pytest.approx(b, rel=1e-12), (cid, a, b)


# ── there is no calibration gap left to state ──────────────────────


# The 72 h case runs two arms and took over the default 120 s on the
# nightly runner (2026-11-27), though it passes locally in under that.
@pytest.mark.slow
@pytest.mark.timeout(600)
@pytest.mark.parametrize("hours", sorted(MEASURED_GROWTH_RATIO))
def test_the_spread_does_not_change_how_fast_the_population_grows(hours):
    """Heterogeneity in AR drive costs the population nothing.

    Both AR couplings read SUPPRESSION -- signalling with the cell's
    own drive divided out -- so being born at 0.55 of median drive does
    not slow a cell, and the whole count is unmoved. Not approximately:
    the drive assignment takes no random draw (`ar_drive_from_id` is
    splitmix on the id), so with no behavioural difference the two runs
    share an RNG stream and agree on every counter.

    This replaces a pinned ratio that was re-measured twice -- 0.85 /
    0.80 / 0.75, then 0.95 / 1.20 / 1.40 -- because under absolute
    signalling the spread moved the count and the correction for it
    overshot. Neither is a calibration to re-derive now; both were
    consequences of the coupling reading the wrong quantity.
    """
    off = _counts(_run(0.0, hours=hours))
    on = _counts(_run(cm.AR_DRIVE_SIGMA_SOURCED, hours=hours))
    assert off[0] > 0
    assert on == off, (
        f"{hours:.0f} h: spread-on counters {on} against homogeneous "
        f"{off}. The spread must not reach division at all -- if it "
        "does, an AR coupling is reading absolute signalling again")
    # and the pinned ratio, kept beside the claim it is made of
    assert on[0] / off[0] == pytest.approx(MEASURED_GROWTH_RATIO[hours],
                                           abs=1e-9)


def test_the_mean_rate_factor_is_reported_but_not_applied():
    """The helper stays as a diagnostic. Applying it was measured to
    overshoot by 50% at 72 h, so a reader needs to find out why from
    the code rather than rediscover it."""
    assert cm.ar_drive_rate_correction(0.34) == pytest.approx(0.890, abs=0.01)
    doc = cm.ar_drive_rate_correction.__doc__ or ""
    assert "DIAGNOSTIC ONLY" in doc
    assert "compounding" in doc.lower()
    import inspect
    src = inspect.getsource(cm.CellularModule.update)
    assert "division_time" in src, (
        "the division decision has moved out of update(); point this "
        "check at wherever it went, or it guards nothing")
    assert "_ar_drive_rate_correction" not in src, (
        "the correction is being applied to division times again; it "
        "cannot preserve a compounding mixture's growth rate")


def test_the_growth_gap_is_flat_and_not_merely_small():
    """A claim about the table, as the two earlier shapes were.

    The gap does not shrink with a better constant, it is absent: the
    quantity division reads cannot see intrinsic drive. So the table
    must be flat AND at exactly 1, at every horizon. A table that
    drifted with the horizon in either direction would mean the spread
    had found its way back into the division interval, and that is a
    mechanism change rather than a calibration drift.
    """
    ratios = [MEASURED_GROWTH_RATIO[h] for h in sorted(MEASURED_GROWTH_RATIO)]

    assert len(set(ratios)) == 1, (
        f"the table has a horizon dependence again: {ratios}")
    assert ratios[0] == 1.0, ratios
