"""Like-for-like comparisons and top-k recall, on the scores already computed."""
import collections, sys
import os
# Repo root, two directories up from scripts/tesla_benchmark/.
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import (load_tsv, auprc_by_patient, median)
from cognisom.genomics.mhcflurry_binding import predict_binding_batch

rows = load_tsv(sys.argv[1] if len(sys.argv) > 1 else "labels.tsv")
res = predict_binding_batch([r["peptide"] for r in rows],
                            [r["allele"] for r in rows])
for r, s in zip(rows, res):
    r["presentation"] = s.presentation_score
    r["neg_measured"] = None if r["measured_nm"] is None else -r["measured_nm"]

ORDER = ["1", "2", "3", "10", "12", "16"]

print("LIKE-FOR-LIKE: only the 503 rows that HAVE a measured affinity")
sub = [r for r in rows if r["measured_nm"] is not None]
for key, name in (("presentation", "predicted presentation"),
                  ("neg_measured", "MEASURED affinity (the assay)")):
    per = auprc_by_patient(sub, key)
    vals = [per[p]["auprc"] for p in ORDER if p in per]
    print(f"  {name:<32} median {median(vals):.3f}  "
          f"per-patient " + " ".join(f"{per[p]['auprc']:.3f}" for p in ORDER))

print("\nTOP-K by the shipped ranking: positives captured per patient")
print("  patient  pos   top5  top10  top20   (of pos)")
tot = collections.Counter()
for p in ORDER:
    g = sorted([r for r in rows if r["patient"] == p],
               key=lambda r: (-r["presentation"], r["peptide"]))
    pos = sum(r["validated"] for r in g)
    caught = {k: sum(r["validated"] for r in g[:k]) for k in (5, 10, 20)}
    for k in (5, 10, 20):
        tot[k] += caught[k]
    tot["pos"] += pos
    print(f"    {p:>4}  {pos:4d}   {caught[5]:4d}  {caught[10]:5d}  "
          f"{caught[20]:5d}")
print(f"   TOTAL  {tot['pos']:4d}   {tot[5]:4d}  {tot[10]:5d}  {tot[20]:5d}")
for k in (5, 10, 20):
    picks = k * 6
    print(f"  top-{k:<2} over 6 patients: {tot[k]}/{tot['pos']} positives "
          f"= {100*tot[k]/tot['pos']:.0f}% recall, "
          f"{tot[k]}/{picks} picks = {100*tot[k]/picks:.0f}% precision "
          f"(base rate 6.1%)")
