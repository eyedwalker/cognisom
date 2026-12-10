# TESLA structure test -- written 2026-12-10, BEFORE any complex has been folded

## Status when this was written

No Biohub account exists. No API key exists. No peptide-MHC complex has been folded by
anything. This document is written first on purpose: `PREREGISTRATION.md` fixes the rule
"No threshold, weight, or transform gets adjusted after seeing a number", and a structural
score has far more degrees of freedom than a ranking order does -- which construct, which
confidence metric, how to combine it. Each of those is a place to tune until the number
looks good. They are fixed below.

## What is being tested

Does ESMFold2's confidence in a folded peptide-MHC class I complex add ranking signal
beyond the shipped presentation score?

The peptide list and the labels are TESLA's (Wells 2020 Table S4, `master-bindings-selected`),
unchanged from the parent test: 608 rows, 13 distinct 2-field alleles, 6 patients, 37
positives. The peptide-GENERATION half of the pipeline is not under test. Only whether a
structural number improves the order.

## Prior: LOW, and that estimate is measured rather than modest

On this exact set, ranking by the **measured binding assay** is WORSE than ranking by
predicted presentation -- 0.116 against 0.270 on the same 503 rows. Better biophysics has
already lost here once. The parent test's secondary prediction (that tumour abundance would
improve on presentation) was also REFUTED, 0.151 against a 0.303 control.

Two candidate additions have been tested on this set and two have failed. A third failing is
the modal outcome. It will be reported as such, and the write-up happens either way.

## The construct (pre-specified)

Three chains, submitted as one complex to `fold_all_atom`:

1. **HLA class I heavy chain, extracellular domain only.**
2. **Mature beta-2-microglobulin**, 99 residues (UniProt P61769 residues 21-119).
3. **The peptide**, 8-14 residues exactly as TESLA gives it.

Sources, all fetched 2026-12-10 and pinned in `alleles_manifest.tsv`:

| what | source |
|---|---|
| allele sequences | IPD-IMGT/HLA **release 3.66.0**, reference 4-field allele per 2-field name |
| signal peptide length | IMGT's own per-allele protein feature annotation -- 24 for all 13 |
| extracellular boundary | UniProt per locus: A `P04439` 25-308, B `P01889` 25-309, C `P10321` 25-308 |
| mature chain lengths | A 284, B 285, C 284 residues after the signal peptide |

**Why not the full mature chain.** It carries a transmembrane helix and a cytoplasmic tail.
Folding a membrane protein with no membrane is predictably wrong in a region nobody is asking
about, and it costs tokens in every one of 608 submissions.

**Why not the ESM Atlas UniProt resolver.** Asked for `P01892` (HLA-A*02:01) it returns
`P04439` -- HLA-A at gene level -- with HTTP 200 and no warning. The class I binding groove is
exactly what differs between alleles, so that substitution would have folded the same groove
608 times and produced a confident null. All 13 alleles are therefore resolved from IMGT, and
each one's IMGT P-group is checked to start with the 2-field name TESLA gave, because a
P-group is defined as identical in the peptide-binding region.

**Verified before folding:** the 13 construct chains are 13 DISTINCT sequences.

## The score (pre-specified)

- **PRIMARY: mean pLDDT over the peptide chain's residues only.** The peptide is the variable
  part and the part the label is about.
- **SECONDARY: mean PAE over peptide-to-heavy-chain residue pairs.**
- **REPORTED, AND PREDICTED TO BE CONFOUNDED: ipTM.** The largest interface in this complex
  is heavy chain to beta-2-microglobulin, which is near-identical in all 608 complexes. An
  interface score dominated by an invariant interface cannot carry peptide-level signal. This
  is stated now because ipTM is the obvious number to reach for off the API, and a null from
  ipTM would be a null for the wrong reason.

## The combination (pre-specified, exhaustive)

Exactly three arms. No weighted sum, no learned combination, no threshold, no transform
beyond the one stated.

- **C1** rank by the primary confidence alone.
- **C2** rank by `presentation_score * (peptide_pLDDT / 100)`.
- **CONTROL** rank by `presentation_score` alone, on the SAME rows as C1 and C2.

The control is recomputed on the surviving subset rather than taken from `scores.json`, for
the same reason the parent test recomputed it for S1: a subset can score higher than the whole
set, and the published 0.267 is not a like-for-like comparator for any subset.

## The metric (inherited, unchanged)

Per-patient AUPRC via `average_precision` in `score.py`; median across the 6 patients; spread
reported alongside, never the median alone. Never pooled across patients -- different base
rates and allele sets make pooling a different and easier question. Patients 10, 12 and 16
have 3-4 positives each, so one rank change moves them a long way.

## Pre-specified predictions

- **P1 (the risky one).** C2 does **not** beat the control by more than **0.03** median
  per-patient AUPRC. In plain terms: complex confidence adds nothing useful to the shipped
  ranking. If C2 beats the control by more than 0.03, P1 is WRONG and gets reported wrong.
- **P2.** C1 alone scores **below 0.15** median per-patient AUPRC. Confidence alone is a weak
  ranker -- better than the 0.043 median base rate, far short of the 0.267 presentation score.
- **P3.** ipTM's coefficient of variation across the 608 complexes is **below 0.10**, i.e. it
  really is near-constant and therefore confounded as argued above.
- **P4 (a construct check, not a hypothesis).** Mean pLDDT over the **heavy-chain** residues
  is **above 85** for all 13 alleles. The class I fold is abundant in the PDB and should be
  predicted confidently. If P4 fails, the construct is wrong -- wrong boundary, wrong chain
  order, wrong submission -- and nothing else in this document can be read until it is fixed.

P1 is the prediction that decides whether the pilot was worth running. P4 is the one that
decides whether the pilot ran at all.

## Rules fixed in advance

- One fold per (allele, peptide). No re-fold to improve a number. A failed item is resubmitted
  at most once, and only for a transport failure -- never because its confidence looked wrong.
- The ESMFold2 model version is recorded on every row.
- **No row is dropped after a score is seen.** If a fold fails, the row is excluded from ALL
  THREE arms including the control, so the comparison stays like-for-like, and the count of
  excluded rows is reported.
- 37 positives in total. A median AUPRC difference below 0.03 is inside what this set can
  resolve, which is why P1's band is 0.03 and not 0. A positive result at 0.04 is reported as
  fragile, not as a finding.
- If P1 turns out wrong -- structure genuinely helps -- that is a surviving positive
  prediction and not a validation of the platform. The discriminating power would be
  ESMFold2's; what is ours is the construct and the choice of score.
- Costs about 24 credits (608 complexes, ~392 tokens each). The budget is not a reason to
  narrow the peptide set after the fact.

## What this test cannot answer

Whether a T cell exists for any of these peptides. The platform's TCR recognition gate is a
hash that ignores predicted affinity, and it would ignore a structural score identically. A
confidently folded complex is a statement about geometry, not about a repertoire.
