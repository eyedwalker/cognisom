"""A significance test for Moran's I that had no weight matrix in it.

``SpatialData.compute_spatial_stats`` reported a p-value for spatial
autocorrelation computed like this::

    expected_i = -1.0 / (n - 1)
    var_i = 1.0 / n if n > 10 else 0.5
    z_score = (morans_i - expected_i) / max(np.sqrt(var_i), 1e-10)
    p_value = float(2 * (1 - min(1.0, 0.5 * (1 + np.tanh(0.7 * abs(z_score))))))

The null variance of Moran's I depends on the weight matrix entirely --
through S0, S1 and S2, the sums of its weights, their symmetrised squares
and its row/column totals -- and there is no term for W anywhere above.
The p-value was therefore a function of ``(morans_i, n)`` alone: a code
constant wearing the clothes of a significance test. Reconstructing the
rule with no access to the coordinates at all reproduced every shipped
p-value bit for bit (``test_the_old_rule_predicted_every_shipped_p_value``),
and ``p < 0.05`` collapsed to a fixed threshold on Moran's I -- 0.1800 at
n=200, 0.3497 at n=50 -- whatever the geometry of the section.

Two separate errors, both measured on the 200-spot synthetic prostate
section this repo ships:

* **the variance.** 1/n = 0.005000 against a true randomisation variance
  of 0.001373 for CD8A, so the SD was 1.9x too large and every z-score was
  roughly halved. Verified independently: the variance of Moran's I over
  40,000 random permutations of CD8A is 0.001357, which the Cliff & Ord
  closed form matches to 1.1% and 1/n misses by 3.7x.
* **the tail.** ``2(1 - (1 + tanh(0.7|z|))/2)`` decays like
  ``2exp(-1.4|z|)``, not like a normal tail. At z=5 it returns 1.8e-3
  where the true two-tailed p is 5.7e-7, about 3000x too large.

Both errors push the p-value up, so the page understated spatial
structure: of 13 genes with any variation on the synthetic section, six
(PDCD1, CD163, IFNG, AR, ACTA2, CD68) were called not clustered at
alpha=0.05 and are clustered under the correct test. AR went from p=0.0506
to p=7.1e-10. Page 30 of the dashboard prints this number next to a
caption explaining what Moran's I measures.

And the familiar shape, where a failure returns a usable-looking number:
a gene that is zero at every spot divided 0 by 0, took ``morans_i = 0.0``
and then scored **p = 0.9503** -- a definite, printed verdict of "measured,
not clustered" on a gene with no data. TP53, PTEN, MS4A1 and CD19 are all
zero at every spot of the shipped synthetic section, so the page printed
that for four genes. Below ten spots the function returned
``SpatialStats(gene, 0.0, 1.0, 0, 0)``: a p-value of 1.0 and a Moran's I of
0.0 from, in the limit, a single spot.

The catalogued finding said the ``else 0.5`` floor beside the variance was
dead. It was not, quite: ``len(expr) < 10`` returns early, so the floor
fired at exactly n == 10, where it used 0.5 against a true variance of
0.0065 -- an SD inflated 8.75x, turning I=0.349 into p=0.573.

Fixed by computing the real thing: the randomisation null variance from
the weight matrix the function already builds, and an exact normal tail
via ``math.erfc``. Moran's I itself is untouched and bit-identical. Where
no null variance exists -- a constant gene, fewer than ten spots, or the
closed form going non-positive -- ``p_value`` is None and
``p_value_reason`` says which, because "no data" and "no clustering" must
not be the same number.

Still open, and NOT fixed here: ``hotspot_count`` is the number of spots
above the 90th percentile of a local score, so it is n/10 by construction
for any gene with any variation (measured: exactly 20 of 200 for all six
immune genes the page tabulates), while the field was documented as
"Number of significant hotspots (Gi*)". The comment now says what the
number is; a real Gi* with its own null is separate work.

Also outstanding: ``cognisom/dashboard/_pages/30_spatial_tissue.py`` reads
``stats.p_value`` with ``f"{stats.p_value:.4f}"`` and
``stats.p_value < 0.05``, neither of which accepts None. The default
synthetic page never produces a None (verified: all six tabulated genes
have variation), but an uploaded h5ad with a flat gene would, so that page
needs ``p_value_display`` and ``is_clustered()``, which this change adds
for it. That file is not owned by this change.

These tests use the in-repo synthetic generator and hand-built arrays. No
network, no GPU, no scanpy.
"""
from __future__ import annotations

import ast
import inspect
import math

import numpy as np
import pytest

from cognisom.genomics.spatial_transcriptomics import (
    SpatialData,
    SpatialSpot,
    SpatialStats,
)


# ── the rule this file removes, reconstructed ────────────────────────
#
# Note what it cannot take as an argument: the coordinates, or W. That is
# the defect, so the reconstruction has to be spelled with that signature.

def _old_rule(morans_i: float, n: int) -> float:
    expected_i = -1.0 / (n - 1)
    var_i = 1.0 / n if n > 10 else 0.5
    z = (morans_i - expected_i) / max(np.sqrt(var_i), 1e-10)
    return float(2 * (1 - min(1.0, 0.5 * (1 + np.tanh(0.7 * abs(z))))))


def _row_standardised_knn_weights(coords: np.ndarray) -> np.ndarray:
    """The weight matrix compute_spatial_stats builds, built here too."""
    n = len(coords)
    k = min(6, n - 1)
    W = np.zeros((n, n))
    for i in range(n):
        d = np.sqrt(((coords - coords[i]) ** 2).sum(axis=1))
        d[i] = np.inf
        for j in np.argsort(d)[:k]:
            W[i, j] = 1.0
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return W / row_sums


def _data_from(coords: np.ndarray, values: np.ndarray,
               gene: str = "G") -> SpatialData:
    d = SpatialData()
    d.gene_names = [gene]
    d._expression_matrix = np.asarray(values, dtype=float).reshape(-1, 1)
    d.spots = [SpatialSpot(barcode=f"s{i}", x=float(coords[i, 0]),
                           y=float(coords[i, 1])) for i in range(len(coords))]
    return d


@pytest.fixture(scope="module")
def section() -> SpatialData:
    d = SpatialData()
    d.load_synthetic_prostate(n_spots=200, seed=42)
    return d


# ── the headline: the p-value did not depend on the weight matrix ────

def test_the_old_rule_predicted_every_shipped_p_value(section):
    """(morans_i, n) alone reproduced the output, so nothing else was in it.

    These are the numbers the page printed, to 8 decimal places, from a
    function that never saw a coordinate.
    """
    was_printed = {
        "CD8A": 0.02476065,
        "PDCD1": 0.10400312,
        "CD163": 0.05663220,
        "COL1A1": 0.04335393,
        "KRT8": 0.01260517,
        "GZMB": 0.04293912,
    }
    for gene, old_p in was_printed.items():
        morans_i = section.compute_spatial_stats(gene).morans_i
        assert _old_rule(morans_i, 200) == pytest.approx(old_p, abs=5e-9)


def test_significance_used_to_reduce_to_a_fixed_threshold_on_morans_i(section):
    """With no W in it, p < 0.05 was a constant cut-off on I for each n.

    Measured by bisection on the old rule: 0.1800 at n=200. Any gene above
    it was 'significant' on any tissue, however the spots were arranged.
    """
    assert _old_rule(0.1801, 200) < 0.05
    assert _old_rule(0.1799, 200) > 0.05
    assert _old_rule(0.3498, 50) < 0.05
    assert _old_rule(0.3496, 50) > 0.05


def test_the_null_variance_now_moves_when_only_the_weight_matrix_changes():
    """The claim, isolated: same data, same n, three geometries.

    The old rule had one answer for all three (1/n = 0.005000) because it
    had no argument to put W in.
    """
    section = SpatialData()
    section.load_synthetic_prostate(n_spots=200, seed=42)
    dev = section.get_expression("CD8A") - section.get_expression("CD8A").mean()
    n = 200
    rng = np.random.RandomState(7)

    variances = {}
    for label, coords in [
        ("real", section.get_coordinates()),
        ("shuffled", rng.uniform(0, 300, size=(n, 2))),
        ("one dimension", np.column_stack([np.arange(n, dtype=float),
                                           np.zeros(n)])),
    ]:
        W = _row_standardised_knn_weights(coords)
        var, reason = SpatialData._morans_null_variance(W, dev, n)
        assert reason is None
        variances[label] = var

    # Measured: 0.00137264, 0.00138506, 0.00154806. The 1-D lattice is the
    # outlier because a line has a different S1 (66.33 against 59.17).
    assert variances["real"] == pytest.approx(0.00137264, rel=1e-4)
    assert variances["one dimension"] == pytest.approx(0.00154806, rel=1e-4)
    assert len(set(variances.values())) == 3, (
        "three different weight matrices must not share one null variance")


def test_the_null_variance_matches_the_permutation_distribution(section):
    """Ground truth, not algebra: the randomisation variance IS the
    variance of Moran's I over permutations of the data, so permute and
    look. 4000 permutations at n=60 carry ~2.2% relative sampling error;
    measured ratio 1.004, against 0.26 for the 1/n the code used.
    """
    coords = section.get_coordinates()[:60]
    values = section.get_expression("CD8A")[:60]
    n = 60
    dev = values - values.mean()
    W = _row_standardised_knn_weights(coords)
    s0, m2 = W.sum(), (dev ** 2).sum()

    rng = np.random.RandomState(1234)
    # One row per permutation of the data; I = n (dev_p . W dev_p) / (S0 m2).
    batch = np.stack([dev[rng.permutation(n)] for _ in range(4000)])
    sampled = n * np.einsum("bi,bi->b", batch @ W, batch) / (s0 * m2)
    observed_var = float(sampled.var(ddof=1))

    closed_form, reason = SpatialData._morans_null_variance(W, dev, n)
    assert reason is None
    assert observed_var / closed_form == pytest.approx(1.0, abs=0.10)

    # ...and the expression that was there is nowhere near it.
    assert observed_var / (1.0 / n) < 0.5


def test_one_over_n_was_off_by_a_factor_of_four(section):
    """Pinned beside the claim: 1/n = 0.005000, true 0.001373 at n=200."""
    dev = section.get_expression("CD8A") - section.get_expression("CD8A").mean()
    W = _row_standardised_knn_weights(section.get_coordinates())

    var, _ = SpatialData._morans_null_variance(W, dev, 200)

    assert (1.0 / 200) / var == pytest.approx(3.64, rel=0.01)


# ── the tail is a normal tail now ────────────────────────────────────

def test_the_p_value_is_the_normal_tail_of_the_z_score(section):
    """p == erfc(|z|/sqrt 2), with z built from the W-dependent variance."""
    stats = section.compute_spatial_stats("CD8A")
    dev = section.get_expression("CD8A") - section.get_expression("CD8A").mean()
    W = _row_standardised_knn_weights(section.get_coordinates())
    var, _ = SpatialData._morans_null_variance(W, dev, 200)

    z = (stats.morans_i - (-1.0 / 199)) / math.sqrt(var)

    assert z == pytest.approx(5.970, rel=1e-3)
    assert stats.p_value == pytest.approx(math.erfc(abs(z) / math.sqrt(2.0)))
    assert stats.p_value == pytest.approx(2.3728e-09, rel=1e-3)


def test_the_old_tail_was_not_a_normal_tail():
    """2exp(-1.4|z|) against exp(-z^2/2): they part company fast."""
    for z, tanh_p, normal_p in [(2.0, 1.146e-01, 4.550e-02),
                                (5.0, 1.822e-03, 5.733e-07),
                                (8.0, 2.735e-05, 1.244e-15)]:
        assert _old_rule(-1.0 / 199 + z * math.sqrt(1 / 200), 200) == (
            pytest.approx(tanh_p, rel=1e-3))
        assert math.erfc(z / math.sqrt(2.0)) == pytest.approx(normal_p, rel=1e-3)


def test_six_genes_change_verdict_because_the_variance_was_too_wide(section):
    """The user-visible consequence: the page said 'not clustered'."""
    flipped = ["PDCD1", "CD163", "IFNG", "AR", "ACTA2", "CD68"]
    for gene in flipped:
        stats = section.compute_spatial_stats(gene)
        assert stats.morans_i > 0.1
        assert _old_rule(stats.morans_i, 200) > 0.05, gene
        assert stats.p_value < 0.05, gene
        assert stats.is_clustered() is True, gene


# ── absence is not agreement ─────────────────────────────────────────

def test_a_gene_that_is_zero_everywhere_now_has_no_p_value(section):
    """It used to divide 0 by 0, call it I=0.0, and score p=0.9503."""
    assert _old_rule(0.0, 200) == pytest.approx(0.95029479, abs=5e-9)

    for gene in ["TP53", "PTEN", "MS4A1", "CD19"]:
        stats = section.compute_spatial_stats(gene)

        assert math.isnan(stats.morans_i), gene
        assert stats.p_value is None, gene
        assert "undefined" in (stats.p_value_reason or "")
        assert "200 spots" in (stats.p_value_reason or "")


def test_fewer_than_ten_spots_keeps_morans_i_but_refuses_the_test():
    """It used to return a flat SpatialStats(gene, 0.0, 1.0, 0, 0): a
    p-value of 1.0 and an I of 0.0, neither of them measured.

    At n=5, k=min(6,n-1)=4 makes every spot everyone's neighbour, and a
    complete row-standardised graph gives I = -1/(n-1) = -0.25 exactly.
    That is the real answer for this weight matrix, so report it.
    """
    data = _data_from(np.column_stack([np.arange(5.0), np.zeros(5)]),
                      np.arange(5.0))

    stats = data.compute_spatial_stats("G")

    assert stats.morans_i == pytest.approx(-0.25)
    assert stats.p_value is None
    assert "below 10 spots" in stats.p_value_reason
    assert "got 5" in stats.p_value_reason


def test_a_single_spot_is_not_a_measurement_of_anything():
    data = _data_from(np.zeros((1, 2)), np.array([1.0]))

    stats = data.compute_spatial_stats("G")

    assert math.isnan(stats.morans_i)
    assert stats.p_value is None
    assert "at least 2 spots" in stats.p_value_reason


def test_the_floor_that_fired_at_exactly_ten_spots_is_gone():
    """The catalogued finding called `else 0.5` dead. `len(expr) < 10`
    returns early and `n > 10` is false only at n == 10, so it was live
    for exactly one value of n -- and there it used var=0.5 against a true
    0.0065, an SD 8.75x too wide.
    """
    coords = np.column_stack([np.arange(10.0), np.zeros(10)])
    data = _data_from(coords, np.arange(10.0))

    stats = data.compute_spatial_stats("G")

    assert stats.morans_i == pytest.approx(0.349495, rel=1e-5)
    assert _old_rule(stats.morans_i, 10) == pytest.approx(0.573201, rel=1e-5)
    assert stats.p_value == pytest.approx(1.1815e-08, rel=1e-3)

    dev = np.arange(10.0) - 4.5
    var, _ = SpatialData._morans_null_variance(
        _row_standardised_knn_weights(coords), dev, 10)
    assert var == pytest.approx(0.0065245, rel=1e-4)


def test_a_nan_in_the_expression_matrix_gets_no_p_value():
    """Reachable from real data: AnnData objects carry NaN. One of them
    makes the variance NaN, and NaN is not a variance.
    """
    values = np.arange(20.0)
    values[3] = np.nan
    data = _data_from(np.column_stack([np.arange(20.0), np.zeros(20)]), values)

    stats = data.compute_spatial_stats("G")

    assert math.isnan(stats.morans_i)
    assert stats.p_value is None
    assert "not finite" in stats.p_value_reason


def test_the_variance_cannot_go_non_positive_for_these_weights():
    """Records what the `var_i <= 0` guard is: defensive, not observed.

    The closed form goes non-positive once the kurtosis b2 exceeds a value
    set by S0, S1 and S2. For the 6-nearest-neighbour row-standardised
    weights this class builds, that value sits above the largest b2 any
    data can reach -- b2 is maximised by a single spike -- so the guard
    does not fire. The margin narrows with n on a 1-D arrangement: +0.119
    at n=44 here, and +0.003 at n=1500 when checked separately, against
    ~0.3 in 2-D. Thin, which is why the guard stays.

    If the weighting scheme ever changes, this test is what says whether
    that guard became live.
    """
    def kurtosis_that_would_zero_the_variance(W, n):
        s0 = W.sum()
        s1 = 0.5 * ((W + W.T) ** 2).sum()
        s2 = ((W.sum(axis=1) + W.sum(axis=0)) ** 2).sum()
        a = n * ((n * n - 3 * n + 3) * s1 - n * s2 + 3 * s0 * s0)
        b_coeff = (n * n - n) * s1 - 2 * n * s2 + 6 * s0 * s0
        denom = (n - 1) * (n - 2) * (n - 3) * s0 * s0
        return (a - (1.0 / (n - 1)) ** 2 * denom) / b_coeff

    rng = np.random.RandomState(0)
    margins = []
    for n in range(10, 45):
        for coords in (rng.uniform(0, 300, size=(n, 2)),
                       np.column_stack([np.arange(float(n)), np.zeros(n)])):
            W = _row_standardised_knn_weights(coords)
            spike = np.zeros(n)
            spike[0] = 1.0
            dev = spike - spike.mean()
            b2_max = n * (dev ** 4).sum() / ((dev ** 2).sum() ** 2)
            margins.append(kurtosis_that_would_zero_the_variance(W, n) - b2_max)

    # Deterministic: fixed seed, fixed sweep. Narrowest is n=44, 1-D.
    assert min(margins) > 0.0
    assert min(margins) == pytest.approx(0.1186, rel=1e-3)


def test_an_empty_weight_matrix_has_no_null():
    var, reason = SpatialData._morans_null_variance(
        np.zeros((20, 20)), np.arange(20.0) - 9.5, 20)

    assert var is None
    assert "weight matrix is empty" in reason


# ── the fix did not move a valid input ───────────────────────────────

def test_morans_i_is_unchanged_for_every_gene_with_variation(section):
    """Only the p-value changed. These values are from the committed
    version, run side by side against this one.

    NOT exact equality. This asserted `== before` and passed on arm64
    while failing CI on linux x86-64 by 3e-17 relative -- 0.21615732487520922
    against ...925 for CD8A -- because the two platforms sum the same
    products in a different order. The CLAIM is that rewriting the
    significance test left Moran's I alone, and a change that actually
    touched the statistic would move it in the third decimal, not the
    seventeenth. rel=1e-12 is still five orders of magnitude tighter than
    any real change and does not depend on the CPU.
    """
    unchanged = {
        "CD8A": 0.21615732487520925,
        "PDCD1": 0.14160251554347175,
        "CD163": 0.17354963673467072,
        "COL1A1": 0.18738821326349595,
        "KRT8": 0.25056736401448215,
        "GZMB": 0.18788449742655863,
        "TOX": 0.23839872248450159,
        "PRF1": 0.06931689659198861,
        "IFNG": 0.17105104646179833,
        "AR": 0.17939787899828008,
        "ACTA2": 0.16415608881029228,
        "FAP": 0.21664575812832224,
        "CD68": 0.10744517172369467,
    }
    for gene, before in unchanged.items():
        assert section.compute_spatial_stats(gene).morans_i == pytest.approx(
            before, rel=1e-12), gene


def test_the_hotspot_counts_are_unchanged(section):
    """They are n/10 by construction -- see this file's docstring -- but
    this change must not move them either way.
    """
    for gene in ["CD8A", "PDCD1", "CD163", "COL1A1", "KRT8", "GZMB"]:
        stats = section.compute_spatial_stats(gene)
        assert (stats.hotspot_count, stats.coldspot_count) == (20, 20), gene


# ── what a caller can do with None ───────────────────────────────────

def test_a_missing_p_value_does_not_format_as_a_number(section):
    assert section.compute_spatial_stats("CD8A").p_value_display == "2.373e-09"

    absent = section.compute_spatial_stats("TP53").p_value_display
    assert absent.startswith("n/a (")
    assert "undefined" in absent


def test_not_knowing_is_not_evidence_of_clustering(section):
    assert section.compute_spatial_stats("TP53").is_clustered() is False
    assert section.compute_spatial_stats("CD8A").is_clustered() is True
    # I <= 0.1 is not clustering however small the p-value.
    assert section.compute_spatial_stats("PRF1").morans_i < 0.1
    assert section.compute_spatial_stats("PRF1").is_clustered() is False


def test_the_p_value_field_admits_absence_in_its_type():
    import typing

    hints = typing.get_type_hints(SpatialStats)

    assert hints["p_value"] == typing.Optional[float]
    assert hints["p_value_reason"] == typing.Optional[str]


# ── the guard: match the construct, not a substring ──────────────────
#
# This file's own prose quotes the removed expression, and so does the
# docstring of _morans_null_variance, on purpose: that is why these guards
# walk the AST of the two function bodies instead of grepping the module.

def _function_ast(name: str) -> ast.FunctionDef:
    tree = ast.parse(inspect.getsource(
        inspect.getmodule(SpatialData)))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found")


def test_no_variance_is_chosen_by_a_conditional_on_the_spot_count():
    """Forbids `<const> if n <op> <const> else <const>` as a value --
    the shape of `1.0 / n if n > 10 else 0.5` -- in either function.
    """
    for name in ("compute_spatial_stats", "_morans_null_variance"):
        for node in ast.walk(_function_ast(name)):
            if not isinstance(node, ast.IfExp):
                continue
            names = {d.id for d in ast.walk(node.test)
                     if isinstance(d, ast.Name)}
            assert "n" not in names, (
                f"{name} picks a value from a conditional on n alone")


def test_the_variance_is_computed_from_the_weight_matrix():
    """W must be an argument of the variance, and be read in its body."""
    fn = _function_ast("_morans_null_variance")

    assert "W" in {a.arg for a in fn.args.args}
    reads = sum(1 for d in ast.walk(fn)
                if isinstance(d, ast.Name) and d.id == "W"
                and isinstance(d.ctx, ast.Load))
    assert reads >= 4, "S0, S1 and S2 each need the weight matrix"


def test_the_caller_hands_the_weight_matrix_to_the_variance():
    """A p-value computed from a variance that never received W is the
    defect, whatever the variance function looks like inside.
    """
    calls = [node for node in ast.walk(_function_ast("compute_spatial_stats"))
             if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute)
             and node.func.attr == "_morans_null_variance"]

    assert len(calls) == 1
    passed = {a.id for a in calls[0].args if isinstance(a, ast.Name)}
    assert "W" in passed
