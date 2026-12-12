"""The pre-registered DecoderTCR arm.

PREREGISTRATION_DECODERTCR.md, committed as 20fe1a3 BEFORE this ran.

Arms, fixed in advance:
  DECODER      rank by pll_DecoderTCR-ESMC_300M (higher first)
  DECODER_PCT  rank by background_percentile          [DS1]
  CONTROL      rank by MHCflurry presentation_score, SAME rows

Predictions:
  D1   median per-patient AUPRC is BELOW 0.267
  D2   median per-patient AUPRC is ABOVE 0.086
  D3   the band: outside [0.086, 0.267] the prediction is WRONG
  DS1  background_percentile does NOT beat the raw PLL
  DS2  Spearman rho(PLL, presentation_score) over the 605 rows is > 0.3

The metric is IMPORTED from the benchmark's own score.py, not reimplemented.
605 distinct (allele, peptide) as the document specifies: the 3 duplicated
pairs are all patient 12, all labelled 0, and their labels agree -- verified
here rather than assumed.
"""
import collections
import csv
import json
import math
import os
import pathlib
import statistics
import sys

BENCH = pathlib.Path("/Users/davidwalker/CascadeProjects/cognisom/scripts/tesla_benchmark")
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(BENCH.parent.parent))
from score import load_tsv, average_precision, auprc_by_patient, median  # noqa: E402
from cognisom.genomics.mhcflurry_binding import (  # noqa: E402
    predict_binding_batch, is_mhcflurry_available, active_scorer_name)

# Overridable, because the workbench checkout is not part of this repo.
RESULTS = pathlib.Path(os.environ.get(
    "TESLA_DECODERTCR_RESULTS",
    os.path.expanduser("~/tools/tcr-workbench/results/tesla_full/results.csv")))
ORDER = ["1", "2", "3", "10", "12", "16"]
D_LO, D_HI = 0.086, 0.267


def spearman(xs, ys):
    """Rank correlation with AVERAGE ranks for ties.

    Ties matter here: background_percentile is quantised by the 1000-draw
    background, so it has real ties. Using ordinal ranks would silently
    invent an ordering inside each tie group.
    """
    def ranks(vs):
        order = sorted(range(len(vs)), key=lambda i: vs[i])
        r = [0.0] * len(vs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vs[order[j + 1]] == vs[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy)


def main():
    # ---- the DecoderTCR scores ------------------------------------------
    scored = {}
    statuses = collections.Counter()
    metrics = collections.Counter()
    with open(RESULTS) as fh:
        for r in csv.DictReader(fh):
            statuses[r["status"]] += 1
            metrics[r["metric"]] += 1
            if r["status"] != "Scored":
                continue
            key = (r["hla"].replace("HLA-", "").strip(), r["peptide"].strip())
            scored[key] = {"pll": float(r["score"]),
                           "pct": float(r["background_percentile"]),
                           "bg_n": int(r["background_n"]),
                           "higher_is_better": r["higher_is_better"]}
    print(f"DecoderTCR rows: {dict(statuses)}")
    print(f"metric: {dict(metrics)}")
    if len(scored) != 605:
        sys.exit(f"REFUSING: {len(scored)} pairs scored, not 605")
    hib = {v["higher_is_better"] for v in scored.values()}
    if hib != {"true"}:
        sys.exit(f"REFUSING: higher_is_better is {hib}; the ranking direction "
                 "in the pre-registration assumes higher-is-better")
    bgn = {v["bg_n"] for v in scored.values()}
    print(f"background draws per context: {bgn}")
    if bgn != {1000}:
        sys.exit(f"REFUSING: background_n is {bgn}, not the pre-registered 1000")

    # ---- the labels, deduplicated as the document specifies -------------
    rows = load_tsv(str(BENCH / "labels.tsv"))
    seen, uniq = set(), []
    dup_rows = []
    for r in rows:
        k = (r["allele"], r["peptide"])
        if k in seen:
            dup_rows.append(r)
            continue
        seen.add(k)
        uniq.append(r)
    print(f"\nlabel rows {len(rows)} -> {len(uniq)} distinct pairs "
          f"({len(dup_rows)} dropped)")
    # the document's factual claim about those duplicates, checked not assumed
    assert all(d["patient"] == "12" for d in dup_rows), \
        "the document says all duplicates are patient 12"
    assert all(d["validated"] == 0 for d in dup_rows), \
        "the document says all duplicates are labelled 0"
    print("  duplicates: all patient 12, all labelled 0 -- as the document states")

    # ---- the control, on the SAME rows ----------------------------------
    print(f"\nmhcflurry available: {is_mhcflurry_available()}  "
          f"scorer: {active_scorer_name()}")
    if not is_mhcflurry_available():
        sys.exit("REFUSING to score on the PWM fallback.")
    res = predict_binding_batch([r["peptide"] for r in uniq],
                                [r["allele"] for r in uniq])
    meth = collections.Counter(x.method for x in res)
    print(f"scorer per pair: {dict(meth)}")
    if set(meth) != {"mhcflurry"}:
        sys.exit(f"REFUSING: {meth} -- some pairs silently fell back.")

    missing = 0
    for r, x in zip(uniq, res):
        assert x.peptide == r["peptide"], "peptide misalignment"
        r["presentation"] = x.presentation_score
        s = scored.get((r["allele"], r["peptide"]))
        if s is None:
            missing += 1
            r["pll"] = r["pct"] = None
            continue
        r["pll"] = s["pll"]
        r["pct"] = s["pct"]
    if missing:
        sys.exit(f"REFUSING: {missing} label rows have no DecoderTCR score")
    print("every one of the 605 rows carries a DecoderTCR score and a control")

    def arm(title, key):
        per = auprc_by_patient(uniq, key)
        vals = [per[p]["auprc"] for p in ORDER if p in per]
        print(f"\n{title}")
        print("  patient    n   pos   AUPRC   base")
        for p in ORDER:
            if p in per:
                d = per[p]
                print(f"    {p:>4}  {d['n']:4d}  {d['pos']:4d}  "
                      f"{d['auprc']:.3f}   {d['pos']/d['n']:.3f}")
        m = median(vals)
        print(f"  MEDIAN {m:.4f}   min {min(vals):.3f}  max {max(vals):.3f}")
        return m, vals, {p: per[p]["auprc"] for p in ORDER if p in per}

    print("\n" + "=" * 68)
    print("THE THREE ARMS -- 605 distinct pairs, 6 patients")
    print("=" * 68)
    dec, dec_v, dec_p = arm("DECODER: DecoderTCR PLL (higher first)", "pll")
    pct, pct_v, pct_p = arm("DECODER_PCT: background percentile [DS1]", "pct")
    ctl, ctl_v, ctl_p = arm("CONTROL: MHCflurry presentation score, same rows",
                            "presentation")

    # ---- DS2: are the two scores redundant? -----------------------------
    pairs = [(r["pll"], r["presentation"]) for r in uniq]
    rho = spearman([a for a, _ in pairs], [b for _, b in pairs])
    rho_pct = spearman([r["pct"] for r in uniq], [r["presentation"] for r in uniq])

    # ---- verdicts -------------------------------------------------------
    print("\n" + "=" * 68)
    print("PRE-SPECIFIED VERDICTS")
    print("=" * 68)
    d1 = dec < D_HI
    print(f"  D1  median = {dec:.4f}  (band: below {D_HI})")
    print(f"      {'HELD' if d1 else 'WRONG -- it BEATS MHCflurry; this is the headline'}")
    d2 = dec > D_LO
    print(f"  D2  median = {dec:.4f}  (band: above {D_LO})")
    print(f"      {'HELD' if d2 else 'WRONG -- below 2x the base rate'}")
    d3 = d1 and d2
    print(f"  D3  the band [{D_LO}, {D_HI}] contains {dec:.4f}: "
          f"{'HELD' if d3 else 'WRONG'}")
    ds1 = not (pct > dec)
    print(f"  DS1 percentile {pct:.4f} vs raw PLL {dec:.4f}  "
          f"(band: percentile does NOT beat raw)")
    print(f"      {'HELD' if ds1 else 'WRONG -- length normalisation IS where the signal is'}")
    ds2 = rho > 0.3
    print(f"  DS2 Spearman rho(PLL, presentation) = {rho:+.4f}  (band: > 0.3)")
    print(f"      {'HELD' if ds2 else 'WRONG -- the two are near-independent, so an ensemble is worth building'}")
    print(f"      (secondary, not pre-registered: rho(percentile, presentation) "
          f"= {rho_pct:+.4f})")

    print("\n" + "=" * 68)
    print(f"  DecoderTCR PLL      {dec:.4f}")
    print(f"  background pct      {pct:.4f}")
    print(f"  MHCflurry (control) {ctl:.4f}")
    print(f"  delta vs control    {dec - ctl:+.4f}")
    print("=" * 68)

    out = {
        "preregistration": "scripts/tesla_benchmark/PREREGISTRATION_DECODERTCR.md",
        "preregistration_commit": "20fe1a3",
        "model": "DecoderTCR-ESMC_300M, decodertcr@1.5.0:300M, apple/MLX, float32",
        "metric": dict(metrics),
        "n_rows": len(uniq), "n_positives": sum(r["validated"] for r in uniq),
        "background_draws": sorted(bgn),
        "arms": {"DECODER": dec, "DECODER_PCT": pct, "CONTROL": ctl},
        "spread": {"DECODER": [min(dec_v), max(dec_v)],
                   "DECODER_PCT": [min(pct_v), max(pct_v)],
                   "CONTROL": [min(ctl_v), max(ctl_v)]},
        "per_patient": {"DECODER": dec_p, "DECODER_PCT": pct_p, "CONTROL": ctl_p},
        "decoder_minus_control": dec - ctl,
        "spearman_pll_vs_presentation": rho,
        "spearman_pct_vs_presentation": rho_pct,
        "verdicts": {"D1_held": d1, "D2_held": d2, "D3_held": d3,
                     "DS1_held": ds1, "DS2_held": ds2},
    }
    dest = pathlib.Path(os.path.expanduser("~/tools/tesla_folds/analysis_decodertcr.json"))
    dest.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
