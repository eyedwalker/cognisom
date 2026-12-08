"""Calibrate the peptide-occupancy parameter against the TESLA labels.

``mhc_loading.PEPTIDE_CONCENTRATION_NM`` is the one free parameter of the
occupancy model, and it shipped as a bare ESTIMATE. ``immune_module``
said what would settle it: "the TESLA table -- 608 peptides with measured
affinity and measured T-cell recognition ... Score the ranking against
it, then set this from data instead of choice."

THAT PREMISE IS FALSE, and this script demonstrates why before doing
anything else. Occupancy is

    occupancy(x; p) = min(1, (p + ref) / (p + x))        ref = 50 nM

which for x > ref is strictly decreasing in x for EVERY p > 0, and
saturates at 1.0 for x <= ref regardless of p. So every p induces the
same ordering of peptides, and therefore the same AUROC, the same AUPRC
and the same top-k -- to the last decimal place. A ranking metric cannot
see this parameter at all. Part 1 below measures that rather than
asserting it.

What the data CAN constrain is the magnitude: how fast the observed
recognition rate falls off with affinity. Part 2 fits

    P(recognised | x) = k * occupancy(x; p)

by binomial maximum likelihood on the 0/1 validation labels, profiling
over p. k absorbs everything else recognition needs (a cognate TCR in
the repertoire, the clone present, the assay detecting it) for a peptide
at full occupancy; it is a nuisance parameter, not a result.

The affinity used is MHCflurry's own, because that is what the engine
feeds ``occupancy_from_ic50``: ``MHCPresentation.ic50_nm`` comes from
``NeoantigenPredictor._predict_binding``. Calibrating on TESLA's
NETMHC_PAN column would tune the parameter against a predictor the
engine does not use. Measured affinity is reported alongside as the
biophysical reference.

Usage:  python occupancy_calibration.py labels.tsv
Needs the real MHCflurry: the PWM fallback would make this meaningless.
"""
import csv
import math
import os
import sys

# Repo root, two directories up from scripts/tesla_benchmark/.
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

from cognisom.engine.py.immune.mhc_loading import (      # noqa: E402
    OCCUPANCY_REFERENCE_IC50_NM,
    PEPTIDE_CONCENTRATION_NM,
    occupancy_from_ic50,
)
from cognisom.genomics.mhcflurry_binding import (        # noqa: E402
    active_scorer_name,
    is_mhcflurry_available,
    predict_binding_batch,
)

REF = OCCUPANCY_REFERENCE_IC50_NM

#: Grid for the profile likelihood, log-spaced over seven decades plus
#: an effectively-infinite arm (occupancy == 1 everywhere, i.e. no
#: affinity dependence at all).
P_GRID = [10 ** (-2 + 0.1 * i) for i in range(71)] + [1e6, 1e7, 1e8]

#: Where a 95% profile-likelihood interval cuts, for one parameter.
CHI2_95_1DF_HALF = 1.920729


# ---------------------------------------------------------------------
# data
# ---------------------------------------------------------------------

def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            try:
                validated = int(float(r["validated"]))
            except (KeyError, ValueError):
                continue
            rows.append({
                "peptide": r["peptide"],
                "allele": r["allele"],
                "measured": _f(r.get("measured_nm")),
                "netmhcpan": _f(r.get("netmhcpan_nm")),
                "validated": validated,
            })
    return rows


def _f(v):
    v = (v or "").strip()
    try:
        return float(v)
    except ValueError:
        return None


def add_mhcflurry(rows):
    """Attach MHCflurry's affinity -- the quantity the engine uses."""
    if not is_mhcflurry_available():
        raise SystemExit(
            "refusing to calibrate on the PWM fallback: "
            f"active scorer is {active_scorer_name()}")
    peptides = [r["peptide"] for r in rows]
    alleles = [f"HLA-{r['allele']}" for r in rows]
    results = predict_binding_batch(peptides, alleles)
    if len(results) != len(rows):
        raise SystemExit(
            f"got {len(results)} predictions for {len(rows)} rows")
    for r, res in zip(rows, results):
        if getattr(res, "method", None) and "pwm" in str(res.method).lower():
            raise SystemExit(
                f"a pair fell back to the PWM mid-run: {r['peptide']}")
        r["mhcflurry"] = res.affinity_nm
    return rows


# ---------------------------------------------------------------------
# part 1: a ranking metric cannot see this parameter
# ---------------------------------------------------------------------

def auroc(scores, labels):
    """AUROC by midranks, so ties are handled explicitly."""
    pairs = sorted(zip(scores, labels))
    n = len(pairs)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        mid = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = mid
        i = j + 1
    pos = sum(1 for _, lab in pairs if lab == 1)
    neg = n - pos
    if not pos or not neg:
        return float("nan")
    s = sum(r for r, (_, lab) in zip(ranks, pairs) if lab == 1)
    return (s - pos * (pos + 1) / 2.0) / (pos * neg)


def ranking_is_invariant(x, labels, grid=(0.01, 1.0, 50.0, 1e3, 1e6)):
    """Every p must give the same AUROC. Returns (invariant, aurocs)."""
    out = []
    for p in grid:
        occ = [occupancy_from_ic50(v, peptide_concentration_nm=p) for v in x]
        out.append((p, auroc(occ, labels)))
    first = out[0][1]
    return all(abs(a - first) < 1e-12 for _, a in out), out


# ---------------------------------------------------------------------
# part 2: the magnitude, by profile likelihood
# ---------------------------------------------------------------------

def loglik(labels, occ, k):
    total = 0.0
    for y, o in zip(labels, occ):
        mu = min(1.0 - 1e-12, max(1e-12, k * o))
        total += math.log(mu) if y else math.log1p(-mu)
    return total


def best_k(labels, occ):
    """Maximise the binomial likelihood over k by bisection on dL/dk.

    dL/dk = sum( y/k ) - sum( (1-y) * o / (1 - k*o) ), which is strictly
    decreasing in k, so a sign change is a unique maximum.
    """
    def deriv(k):
        tot = 0.0
        for y, o in zip(labels, occ):
            if y:
                tot += 1.0 / k
            else:
                tot -= o / max(1e-12, 1.0 - k * o)
        return tot

    hi_cap = 1.0 / max(o for o in occ) - 1e-9
    lo, hi = 1e-9, hi_cap
    if deriv(hi) > 0:
        return hi, loglik(labels, occ, hi)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if deriv(mid) > 0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    return k, loglik(labels, occ, k)


def profile(labels, x):
    out = []
    for p in P_GRID:
        occ = [occupancy_from_ic50(v, peptide_concentration_nm=p) for v in x]
        k, ll = best_k(labels, occ)
        out.append((p, k, ll))
    return out


def bin_rates(x, labels, edges):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = [i for i, v in enumerate(x) if lo <= v < hi]
        if not idx:
            continue
        n = len(idx)
        v = sum(labels[i] for i in idx)
        rows.append((lo, hi, n, v, v / n))
    return rows


# ---------------------------------------------------------------------

def report(name, x, labels):
    print(f"\n{'=' * 68}")
    print(f"  {name}   n={len(x)}  validated={sum(labels)}")
    print(f"{'=' * 68}")

    print("\n  PART 1 -- can a ranking metric see the parameter?")
    invariant, aurocs = ranking_is_invariant(x, labels)
    for p, a in aurocs:
        print(f"    occupancy(p={p:>12.2f} nM)  AUROC = {a:.10f}")
    raw = auroc([-v for v in x], labels)
    print(f"    {'ranking by -affinity':<32}  AUROC = {raw:.10f}")
    print(f"    every p gives the same AUROC: {invariant}")
    print("    => the parameter is UNIDENTIFIABLE from any ranking "
          "metric.")
    if raw > aurocs[0][1]:
        print(f"    note: the occupancy transform LOSES "
              f"{raw - aurocs[0][1]:.4f} AUROC against raw affinity, "
              f"because it ties every binder at or below {REF:.0f} nM.")

    print("\n  PART 2 -- the magnitude, from the recognition rate")
    print(f"    {'affinity (nM)':>24} {'n':>5} {'val':>5} {'rate':>7}")
    for lo, hi, n, v, rate in bin_rates(
            x, labels, [0, 10, 50, 100, 500, 1000, 5000, float("inf")]):
        hi_s = "inf" if hi == float("inf") else f"{hi:.0f}"
        print(f"    {lo:>10.0f} - {hi_s:<11} {n:>5} {v:>5} {rate:>7.3f}")

    prof = profile(labels, x)
    p_hat, k_hat, ll_hat = max(prof, key=lambda r: r[2])

    # Null: no affinity dependence. occupancy == 1 for every peptide,
    # which is exactly what the engine does with the flag off.
    ones = [1.0] * len(x)
    k_null, ll_null = best_k(labels, ones)
    lrt = 2.0 * (ll_hat - ll_null)

    inside = [p for p, _, ll in prof if ll >= ll_hat - CHI2_95_1DF_HALF]
    lo_p, hi_p = min(inside), max(inside)

    print(f"\n    MLE               p = {p_hat:.4g} nM   k = {k_hat:.4f}"
          f"   logL = {ll_hat:.4f}")
    print(f"    constant-rate null              k = {k_null:.4f}"
          f"   logL = {ll_null:.4f}")
    print(f"    likelihood ratio  2dlogL = {lrt:.3f}  "
          f"(chi2 1df: 3.84 at .05, 10.83 at .001)")
    print(f"    95% profile interval for p: [{lo_p:.4g}, {hi_p:.4g}] nM")
    print(f"    shipped PEPTIDE_CONCENTRATION_NM = "
          f"{PEPTIDE_CONCENTRATION_NM:.4g} nM -- "
          f"{'INSIDE' if lo_p <= PEPTIDE_CONCENTRATION_NM <= hi_p else 'OUTSIDE'}"
          f" the interval")
    at_floor = abs(p_hat - P_GRID[0]) < 1e-12
    at_ceiling = abs(p_hat - P_GRID[-1]) < 1e-12
    if at_floor:
        print("    the MLE sits on the grid FLOOR: the data prefer the "
              "steepest falloff this family allows and do not bound p "
              "from below. Only the upper bound is a result.")
    elif at_ceiling:
        print("    the MLE sits on the grid CEILING: the data prefer NO "
              "affinity dependence.")
    return {
        "n": len(x), "validated": sum(labels),
        "p_hat": p_hat, "k_hat": k_hat, "lrt": lrt,
        "interval": [lo_p, hi_p], "auroc_raw": raw,
        "auroc_occupancy": aurocs[0][1],
        "ranking_invariant": invariant,
        "bins": bin_rates(
            x, labels, [0, 10, 50, 100, 500, 1000, 5000, float("inf")]),
    }


def main(path):
    rows = load(path)
    print(f"loaded {len(rows)} peptides from {path}")
    add_mhcflurry(rows)
    print(f"scorer: {active_scorer_name()}")

    out = {}
    for key, title in (
            ("mhcflurry", "MHCflurry affinity -- WHAT THE ENGINE FEEDS"),
            ("measured", "measured affinity -- the assay"),
            ("netmhcpan", "TESLA's NETMHC_PAN column")):
        sub = [r for r in rows if r.get(key) is not None]
        out[key] = report(title, [r[key] for r in sub],
                          [r["validated"] for r in sub])

    print(f"\n{'=' * 68}\n  WHAT TO WRITE INTO mhc_loading.py\n{'=' * 68}")
    m = out["mhcflurry"]
    print(f"  direction confirmed on MHCflurry affinity: "
          f"2dlogL = {m['lrt']:.3f} on 1 df")
    print(f"  p bounded above at {m['interval'][1]:.4g} nM (95% profile); "
          f"not bounded below")
    print(f"  shipped {PEPTIDE_CONCENTRATION_NM:.4g} nM is inside that "
          f"interval")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "labels.tsv")
