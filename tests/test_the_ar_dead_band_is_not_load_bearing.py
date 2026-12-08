"""AR_INTACT_ABOVE is not load-bearing, and the reason matters more than
the constant -- MEASURED, 2026-11-17.

The external AR/proliferation tests (493 TCGA prostate tumours, rho
+0.41; 24 paired pre/post-ADT biopsies, rho +0.49) put the 0.95 dead
band under tension: the data show AR activity and proliferation graded
together across the normal range, while the engine has a flat zone
covering most of it. The band was set to 0.95 to keep the Baseline run
bit-identical -- a convenience, not a measurement.

So the band was swept, 0.80/0.90/0.95/0.98/1.00 x both arms x three
seeds, in the shipped section configuration. What came back:

  1. Under a drug, the band is INERT. All five bands gave runs
     identical to every digit, mean PSA included -- while differing
     between SEEDS at the 7th decimal, which is what shows the
     comparison was live rather than a constant echoed back.

  2. Untreated, the band does perturb the random stream -- but by less
     than changing the seed does. Band range of the mean cancer count
     18.7 cells (0.70%) against a worst seed spread of 23; divisions
     0.40% against 25.

  3. THE REASON, and the thing this file pins: the quantity the band
     GATES has almost no cell-to-cell variation within an arm. Every
     untreated cancer cell sits within ~1e-3 of every other. The
     variation is between arms (1.00 / 0.50 / 0.10), not between cells.

(3) is why the band is nearly irrelevant and why moving it would not
answer the external tension. A graded association needs cells that
DIFFER in the gated quantity; the engine gives them all the same
number. Dialling the band narrower would flatten nothing and grade
nothing -- there is nothing in the band's range to grade. It would,
however, move every pinned division count in the suite. So the fix is
cell-to-cell variation, not a different threshold.

UPDATED 2026-12-06, AND THE UPDATE IS THE INTERESTING PART. The
cell-to-cell variation (3) asked for has since landed: ar_drive_sigma
defaults to the sourced 0.34, and absolute AR signalling now spans
0.545 to 1.786 in an untreated arm -- 1.24 wide, where this file
originally measured 3e-4. Finding (3) still holds anyway, because the
band does not gate absolute signalling. Both AR couplings read
SUPPRESSION -- signalling with each cell's own drive divided out -- and
suppression is an arm-level fact by construction, so it still takes
about four discrete values and still has ~1e-3 of within-arm spread.
Every test below therefore measures suppression, which is the quantity
whose relationship to the band decides a branch.

So the external tension is NOT resolved by the spread landing, and the
methods page says so: the engine now has cells that differ in AR drive
and still nothing graded for a cross-tumour correlation to correspond
to, because drive does not reach proliferation. Why it does not --
keying division on absolute signalling made an agonist-driven arm
outgrow vehicle by 33%, contradicting Balbas 2013 -- is recorded at the
division gate in cellular_module and in
test_what_the_ar_spread_can_and_cannot_grade.

Two traps this had to get past, both recorded because each gave a
confident wrong answer first:

  - I predicted the UNTREATED arm would be the band-invariant one,
    since cellular_module says an intact run "takes no draw at all".
    It is the other way round: a drug drops signalling to 0.10, below
    every band, so every band takes the same branch, while untreated
    cells sit a few 1e-4 under 1.0 and a band at 1.00 therefore makes
    86% of the tumour roll a die every step.
  - I then suspected my own sweep harness of leaking state between
    runs in one process. It was not: re-running each cell in a FRESH
    process reproduced the single-process counts exactly, and two
    duplicate runs of one cell came back bit-identical.

The cheap ring configuration below is the same one
test_castration_slows_and_kills_the_dependent_tumour.py uses, because
a section run costs ~3.7 min against the suite's 120 s per-test
timeout. The near-delta shape was confirmed in BOTH: section gives
p01..p99 of 6e-4 over ~2,690 cells, ring 3.5e-4 over 40.
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout

import numpy as np
import pytest

pytest.importorskip("scipy")

from cognisom.modules import cellular_module as cm  # noqa: E402

# Same reduced set as the castration test: the AR path needs cellular,
# spatial, vascular and ar_signaling, and nothing else here reads it.
MODS = {"cellular": True, "spatial": True, "vascular": True,
        "ar_signaling": True, "immune": False, "lymphatic": False,
        "molecular": False, "epigenetic": False, "circadian": False,
        "morphogen": False, "cell_mechanics": False}

#: Measured 2026-11-17, ring/24 h/seed 11. The claim is the SHAPE --
#: one number per arm, no spread between cells -- and these are the
#: numbers beside it. Re-measure, do not re-pin, if they move.
EXPECTED = {
    "untreated": 1.00,
    "enzalutamide": 0.10,
    "castration": 0.50,
}
#: The widest p01..p99 spread any arm showed, as a fraction of that
#: arm's own median. RELATIVE since 2026-12-06, because the arms sit at
#: 0.10, 0.50 and 1.00 and an absolute bound was ten times tighter on
#: one than another. The floor is the AR field solve's own noise, about
#: 1.05e-3 of the level, present at ar_drive_sigma 0 too; this is
#: pinned a factor of three above it because the claim is "no spread",
#: not this exact value.
WIDEST_WITHIN_ARM_SPREAD = 3e-3


def _run(scenario, drugs=None, hours=24.0, seed=11):
    from cognisom.dashboard.engine_runner import EngineRunner
    np.random.seed(seed)
    runner = EngineRunner(tissue="ring", dt=0.05, duration=hours,
                          scenario=scenario, drugs=drugs,
                          modules_enabled=MODS)
    with redirect_stdout(io.StringIO()):
        runner.build()
        runner.run()
    return runner


def _gated(runner) -> np.ndarray:
    """SUPPRESSION per cancer cell -- the quantity the dead band gates.

    This is the number compared against AR_INTACT_ABOVE in both AR
    couplings, so it is the only one whose spread can decide a branch.
    It used to be absolute signalling, read through the cellular
    module's `_ar_signalling`; that wrapper was deleted when the
    division gate was rekeyed, and absolute signalling stopped being
    the gated quantity at the same moment.
    """
    cel = runner.engine.modules["cellular"]
    cancer = [cid for cid, c in cel.cells.items() if c.cell_type == "cancer"]
    return np.asarray(
        [s for s in (cel._ar_suppression(c) for c in cancer)
         if s is not None],
        dtype=float)


def _absolute(runner) -> np.ndarray:
    """ABSOLUTE AR signalling per cancer cell: drive included, gated by
    nothing. Here so the spread this file originally asked for can be
    shown to have arrived."""
    cel = runner.engine.modules["cellular"]
    ar = runner.engine.modules["ar_signaling"]
    cancer = [cid for cid, c in cel.cells.items() if c.cell_type == "cancer"]
    return np.asarray(
        [s for s in (ar.signalling_fraction(c) for c in cancer)
         if s is not None],
        dtype=float)


@pytest.fixture(scope="module")
def _untreated_run():
    return _run("Baseline")


@pytest.fixture(scope="module")
def untreated(_untreated_run):
    return _gated(_untreated_run)


@pytest.fixture(scope="module")
def untreated_absolute(_untreated_run):
    return _absolute(_untreated_run)


@pytest.fixture(scope="module")
def enzalutamide():
    return _gated(_run("Baseline", drugs=("Enzalutamide",)))


@pytest.fixture(scope="module")
def castration():
    return _gated(_run("Androgen Deprivation"))


# ── the shape: one number per arm ──────────────────────────────────


@pytest.mark.slow
@pytest.mark.parametrize("arm", sorted(EXPECTED))
def test_every_cell_in_an_arm_has_the_same_gated_ar_suppression(
        arm, untreated, enzalutamide, castration):
    """The finding, on the quantity the band gates. Cell-to-cell spread
    in suppression within an arm is ~1e-3 of its level, so the engine
    has nothing graded for the band's value to decide between."""
    sig = {"untreated": untreated, "enzalutamide": enzalutamide,
           "castration": castration}[arm]
    assert sig.size, f"{arm}: no mapped cancer cells, nothing measured"
    # RELATIVE: the arms sit at 0.10, 0.50 and 1.00, so an absolute
    # bound would be ten times tighter on one than another.
    spread = float(np.percentile(sig, 99) - np.percentile(sig, 1))
    relative = spread / float(np.median(sig))
    assert relative <= WIDEST_WITHIN_ARM_SPREAD, (
        f"{arm}: gated suppression now spans {relative:.2e} of its "
        f"median between cells (was <= {WIDEST_WITHIN_ARM_SPREAD:.0e}). "
        "This is the quantity that decides a branch, so if it has "
        "started to spread, the band IS load-bearing now and this "
        "file's conclusion no longer holds. Re-measure, update "
        "?page=methods, and do not simply widen this.")
    assert float(np.median(sig)) == pytest.approx(EXPECTED[arm], abs=0.01), (
        f"{arm}: median suppression moved off {EXPECTED[arm]}")


@pytest.mark.slow
def test_the_between_arm_difference_dwarfs_the_between_cell_spread(
        untreated, enzalutamide):
    """All of the engine's GATED variation is between arms. 0.9 apart
    across the drug, ~1e-3 apart between cells in either. Absolute
    signalling is a different story now -- see the test below."""
    between_arms = abs(float(np.median(untreated))
                       - float(np.median(enzalutamide)))
    within = max(
        float(np.percentile(a, 99) - np.percentile(a, 1))
        for a in (untreated, enzalutamide))
    assert between_arms > 100 * within, (
        f"between arms {between_arms:.4f}, within an arm {within:.2e}")


@pytest.mark.slow
def test_absolute_signalling_does_now_vary_between_cells(
        untreated, untreated_absolute):
    """The variation this file originally asked for HAS arrived, and it
    changes nothing about the band -- which is the whole point of
    separating the two quantities.

    Measured 2026-12-06: absolute signalling spans ~1.24 across an
    untreated arm, against the ~3e-4 recorded here on 2026-11-17, while
    the gated quantity in the same cells is still flat. If this ever
    goes back to flat, ar_drive_sigma has been turned off and
    limitation 2 on ?page=methods has regressed.
    """
    absolute_spread = float(untreated_absolute.max()
                            - untreated_absolute.min())
    gated_spread = float(untreated.max() - untreated.min())

    assert absolute_spread > 0.5, (
        f"absolute AR signalling spans only {absolute_spread:.2e}; the "
        "AR drive spread has been turned off")
    assert gated_spread < absolute_spread / 100.0, (
        f"gated {gated_spread:.2e} against absolute {absolute_spread:.2e}"
        " -- a coupling is reading absolute signalling again")


# ── why the band cannot matter under a drug ────────────────────────


@pytest.mark.slow
def test_a_blocked_cell_sits_far_below_every_plausible_dead_band(
        enzalutamide):
    """Enzalutamide puts every cell at ~0.10 of its own baseline --
    below 0.80 as surely as below 1.00. That is why the whole 0.80-1.00
    sweep gave identical treated runs: every band takes the same
    branch."""
    assert float(enzalutamide.max()) < 0.80, (
        f"a blocked cell reached {enzalutamide.max():.4f}; the band "
        "sweep's conclusion that no band can change a treated run "
        "assumed every blocked cell was below 0.80")
    assert float(enzalutamide.max()) < cm.AR_INTACT_ABOVE


@pytest.mark.slow
def test_no_untreated_cell_sits_in_the_band_sensitive_window(untreated):
    """Below 0.98 is where a band of 0.95 differs from one of 0.98.
    Untreated cells are all above it in SUPPRESSION, so only a band at
    1.00 bites -- and that is the drift the dead band exists to absorb.

    Note this would FAIL on absolute signalling, where the lowest
    untreated cell is at 0.545: it is suppression that keeps the band
    inert, not the absence of variation.
    """
    assert float(untreated.min()) >= 0.98, (
        f"an untreated cell fell to {untreated.min():.4f}, inside the "
        "window where the band's value changes which branch is taken")


@pytest.mark.slow
def test_the_dead_band_does_not_change_a_treated_run(monkeypatch):
    """The sweep's headline, at its cheapest: the extreme bands give
    the same treated run. monkeypatch, so the module constant is
    restored for every other test in the session."""
    out = {}
    for band in (0.80, 1.00):
        monkeypatch.setattr(cm, "AR_INTACT_ABOVE", band)
        runner = _run("Baseline", drugs=("Enzalutamide",))
        state = runner.engine.modules["cellular"].get_state()
        out[band] = tuple(state[k] for k in
                          ("n_cancer", "n_normal", "total_divisions",
                           "total_deaths", "androgen_withdrawal_deaths"))
    assert out[0.80] == out[1.00], (
        f"the dead band now changes a treated run: {out}. The methods "
        "page says it cannot, because a blocked cell is below every "
        "band -- check that before changing this.")


class _CountingRandom:
    """Counts calls and delegates, so the stream is untouched."""

    def __init__(self, real):
        self._real = real
        self.n = 0

    def __call__(self, *args, **kwargs):
        self.n += 1
        return self._real(*args, **kwargs)


def _draws(monkeypatch, band, **run_kwargs) -> int:
    monkeypatch.setattr(cm, "AR_INTACT_ABOVE", band)
    counter = _CountingRandom(np.random.random)
    monkeypatch.setattr(np.random, "random", counter)
    _run("Baseline", **run_kwargs)
    return counter.n


@pytest.mark.slow
def test_the_dead_band_decides_whether_an_untreated_cell_draws(monkeypatch):
    """NON-VACUITY for the test above, proved at the mechanism instead
    of the outcome.

    The first attempt at this compared untreated OUTCOMES at 0.95 and
    1.00 and found them equal, which looked like a broken patch. It is
    not: in this cheap ring config the withdrawal hazard at 1.00 is
    rate * (1 - 0.9997), so the extra draws happen and then almost
    never kill anything. The band genuinely changes which BRANCH is
    taken while leaving the 40-cell outcome alone.

    So count the draws. At 0.95 an untreated cell is intact and takes
    none; at 1.00 every AR-dependent cell takes one per step. If those
    two counts were equal, the patch would not be reaching the code and
    this file's treated-arm equality would prove nothing.
    """
    intact = _draws(monkeypatch, 0.95)
    strict = _draws(monkeypatch, 1.00)
    assert strict > intact, (
        f"AR_INTACT_ABOVE=1.00 took {strict} draws against {intact} at "
        "0.95. Equal counts mean the patch is not reaching the hazard "
        "branch, and the treated-arm equality above is vacuous.")
