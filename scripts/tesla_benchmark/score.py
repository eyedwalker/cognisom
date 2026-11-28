"""Score the TESLA peptides with the ranking the platform ships.

Calls predict_binding_batch -- the same public entry the neoantigen
predictor uses -- and orders by presentation_score descending, which is
what `_rank` does when `ranking_basis == "presentation_score"`.
"""
import collections
import json
import sys

import os
# Repo root, two directories up from scripts/tesla_benchmark/.
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

from cognisom.genomics.mhcflurry_binding import (
    predict_binding_batch, is_mhcflurry_available, active_scorer_name)


def load_tsv(path):
    with open(path) as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        out = []
        for line in fh:
            vals = line.rstrip("\n").split("\t")
            r = dict(zip(hdr, vals))
            for k in ("length", "measured_nm", "netmhcpan_nm", "abundance",
                      "stability", "agretopicity", "foreignness"):
                r[k] = float(r[k]) if r[k] else None
            r["validated"] = int(r["validated"])
            out.append(r)
        return out


def average_precision(ranked_labels):
    """AP = mean over positives of precision at that positive's rank."""
    n_pos = sum(ranked_labels)
    if n_pos == 0:
        return None
    hits = 0
    total = 0.0
    for i, y in enumerate(ranked_labels, start=1):
        if y:
            hits += 1
            total += hits / i
    return total / n_pos


def auprc_by_patient(rows, score_key, require=None):
    """Rank within patient by score (desc) and return per-patient AP."""
    per = collections.defaultdict(list)
    for r in rows:
        if require is not None and r[require] is None:
            continue
        if r[score_key] is None:
            continue
        per[r["patient"]].append(r)
    out = {}
    for pid, group in per.items():
        # Deterministic: score desc, then peptide for a stable tie order.
        group = sorted(group, key=lambda r: (-r[score_key], r["peptide"]))
        ap = average_precision([r["validated"] for r in group])
        out[pid] = {"auprc": ap, "n": len(group),
                    "pos": sum(r["validated"] for r in group)}
    return out


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return None
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def main():
    rows = load_tsv(sys.argv[1])
    print(f"mhcflurry available: {is_mhcflurry_available()}  "
          f"scorer: {active_scorer_name()}")
    if not is_mhcflurry_available():
        sys.exit("REFUSING to score on the PWM fallback.")

    peptides = [r["peptide"] for r in rows]
    alleles = [r["allele"] for r in rows]
    results = predict_binding_batch(peptides, alleles)
    assert len(results) == len(rows)

    methods = collections.Counter(res.method for res in results)
    print("scorer per pair:", dict(methods))
    if set(methods) != {"mhcflurry"}:
        sys.exit(f"REFUSING: {methods} -- some pairs silently fell back.")

    for r, res in zip(rows, results):
        assert res.peptide == r["peptide"], "peptide misalignment"
        r["presentation"] = res.presentation_score
        r["affinity_nm"] = res.affinity_nm
        r["processing"] = res.processing_score
        r["neg_affinity"] = -res.affinity_nm
        # Lower nM is a BETTER binder, and auprc_by_patient sorts
        # descending, so an affinity used as a score must be negated.
        # Without this the row is the anti-ranking and scores below the
        # base rate -- which is how the first run reported netMHCpan.
        r["neg_netmhcpan"] = (None if r["netmhcpan_nm"] is None
                              else -r["netmhcpan_nm"])
        r["neg_measured"] = (None if r["measured_nm"] is None
                             else -r["measured_nm"])
        r["pres_x_abund"] = (
            None if r["abundance"] is None
            else res.presentation_score * r["abundance"])

    ties = len(rows) - len({r["presentation"] for r in rows})
    print(f"presentation ties: {ties} of {len(rows)}")

    order = sorted(["1", "2", "3", "10", "12", "16"], key=int)

    def show(title, key, require=None):
        per = auprc_by_patient(rows, key, require=require)
        vals = [per[p]["auprc"] for p in order if p in per]
        print(f"\n{title}")
        print("  patient    n   pos   AUPRC   base")
        for p in order:
            if p not in per:
                continue
            d = per[p]
            print(f"    {p:>4}  {d['n']:4d}  {d['pos']:4d}  "
                  f"{d['auprc']:.3f}   {d['pos']/d['n']:.3f}")
        print(f"  MEDIAN {median(vals):.3f}   "
              f"min {min(vals):.3f}  max {max(vals):.3f}")
        return median(vals), per

    pres_med, pres_per = show(
        "SHIPPED RANKING: presentation_score desc (all rows)", "presentation")
    aff_med, _ = show(
        "reference: raw affinity (the pre-2026-11 ranking)", "neg_affinity")
    net_med, _ = show(
        "reference: TESLA's own NETMHC_PAN affinity (all rows)",
        "neg_netmhcpan")
    meas_med, _ = show(
        "reference: MEASURED binding affinity -- the assay, not a "
        "prediction (503/608 rows)", "neg_measured")

    # S1, on the abundance subset only, both arms on the same rows.
    sub_pres, _ = show(
        "S1 control: presentation, abundance-subset only",
        "presentation", require="abundance")
    sub_both, _ = show(
        "S1: presentation x TUMOR_ABUNDANCE", "pres_x_abund")
    ab_only, _ = show(
        "S1 reference: TUMOR_ABUNDANCE alone", "abundance")

    out = {
        "shipped_presentation_median": pres_med,
        "raw_affinity_median": aff_med,
        "netmhcpan_median": net_med,
        "measured_median": meas_med,
        "s1_presentation_subset": sub_pres,
        "s1_presentation_x_abundance": sub_both,
        "s1_abundance_alone": ab_only,
        "per_patient_shipped": pres_per,
    }
    with open(sys.argv[2], "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nwrote", sys.argv[2])


if __name__ == "__main__":
    main()
