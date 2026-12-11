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

---

## Amendment 1 -- 2026-12-10, still before any complex has been folded

Reading the `fold_all_atom` API reference turned up a response field this document assumed did
not exist. The amendment is recorded rather than silently applied, and it is only admissible
because **no fold has been run and no score has been seen**: the same change made after a
number existed would be the tuning this document exists to prevent.

### What changed: ipTM can be read per chain pair

`fold_all_atom` accepts `include_pair_chains_iptm`, and returns `pair_chains_iptm`, a C x C
matrix over the complex's chains. For the three-chain construct that is a 3 x 3 matrix, so the
**peptide-to-heavy-chain** interface score can be read on its own, separately from the
heavy-chain-to-beta-2-microglobulin interface that the original argument said would swamp it.

This does **not** retract P3. P3 is a claim about *global* ipTM, which remains the single
number the API returns by default and remains confounded for exactly the reason stated: the
dominant interface in this complex is invariant across all 608 rows. P3 stands as written.

### Added, with a band, before any data

- **P5.** The **peptide-to-heavy-chain** entry of `pair_chains_iptm` has a coefficient of
  variation across the 608 complexes **at or above 0.10** -- that is, unlike global ipTM it is
  *not* near-constant. P3 and P5 together test the confound explanation rather than assuming
  it: if global ipTM is flat and the peptide-chain entry varies, the stated reason for P3 is
  confirmed. **If both are flat, the explanation in this document is wrong** and the right
  conclusion is that the model is not resolving the peptide interface at all, which is a
  different and more interesting finding than a null.

### What deliberately did NOT change

- **The three arms stay three.** C1, C2 and CONTROL are unchanged, and the peptide-chain ipTM
  is a *reported secondary*, not a fourth ranking arm. Adding arms multiplies the chance that
  one of them clears a band by luck, and three positives out of four arms would be reported as
  one finding and three attempts -- which is worth less than one arm and one prediction.
- **The primary score stays mean peptide pLDDT.** It was chosen because the peptide is the
  variable part and the part the label is about. That reasoning is not improved by a new field
  being available.
- **P4 stays measured on the pilot's own folds.** `fold_max_accuracy` would be a better
  construct check -- generated MSA, five seeded folds -- and the 13 heavy chains fit inside its
  25-per-day limit in a single day. It will be run as *independent corroboration*, reported
  separately. It does not replace P4, because what P4 has to establish is that the construct
  submitted in the pilot is right, and that can only be checked on the pilot's own submissions.

### One cost note

`include_pae` and `include_pair_chains_iptm` both default to `false`. They must be set on every
submission, because a re-fold to collect a field that was not requested the first time would
break the "one fold per (allele, peptide)" rule in a way that looks innocent.

---

## Amendment 2 -- 2026-12-10, still before any TESLA complex has been folded

Amendment 1 was written against the hosted `fold_all_atom` API. The weights turn out to
be public -- `biohub/ESMFold2.1-Fast`, MIT, ungated, the same model the endpoint serves
-- and the pilot now runs locally on an Apple M5 Max. Running it locally exposed three
choices this document had left open. Each is fixed here, **before any of the 608
complexes has been folded**, because every one of them could otherwise be made after
seeing a number.

One complex has been folded: `GILGFVFTL` on A\*02:01, the influenza M1 58-66 epitope,
**verified absent from `labels.tsv`**. It was folded to establish that the hardware
works, and it is not one of the 608. No TESLA score exists.

### Fix 1: P5 must name WHICH entry, because the matrix is not symmetric

`pair_chains_iptm[c1][c2]` is a **max over the rows of chain `c2`**
(`esm/models/esmfold2/model.py:704`), so the peptide-to-heavy-chain interface has **two
different values**. On the test complex, with chain order `['A' heavy, 'B' B2M,
'C' peptide]`:

| | ->A heavy | ->B B2M | ->C peptide |
|---|---|---|---|
| **A** heavy | 0.9501 | 0.9413 | **0.8982** |
| **B** B2M | 0.9741 | 0.9904 | 0.8838 |
| **C** peptide | **0.9847** | 0.9711 | 0.9865 |

**P5 is measured on `pair_chains_iptm[A][C]` -- `[0][2]`, the entry whose max runs over
the PEPTIDE's rows.** The reason is stated before the data: the peptide is the only part
of the construct that varies across the 608, so the entry computed from peptide rows is
the one that *can* vary. `[C][A]` maxes over 284 invariant heavy-chain rows and is
expected to be the flatter of the two for the same reason P3 expects global ipTM to be
flat.

`[C][A]` is **also reported**, as a secondary, every time `[A][C]` is reported. Reporting
one and not the other is how a non-symmetric metric becomes two chances at one band.

### Fix 2: the seed, the dropout and the device are part of the claim

`ESMFold2InputBuilder.fold` defaults to **`lm_dropout=0.3`** -- the paper's
folding-eval value -- documented as drawing a *fresh mask per loop*, which makes a
repeat fold of the same input an ensemble member rather than a repetition. Measured:

Four folds of the same complex on this machine. With `seed=0, lm_dropout=0.3`, two runs
gave peptide-to-heavy ipTM **0.898201** and **0.898202**; with `seed=0, lm_dropout=0`,
**0.900117** and **0.900159**. So **a seeded fold is reproducible to about 1e-5 but is
NOT bit-identical**, and it is not bit-identical with dropout disabled either -- the
residue is Metal reduction order, not sampling. At roughly 5e-5 relative that is some
three orders of magnitude below the 0.10 coefficient of variation P5 tests, so "one
fold" is well defined for this purpose. Changing `lm_dropout` from 0.3 to 0, however,
moved the value by **1.9e-3** -- about forty times run-to-run noise -- so the dropout
value is pinned here rather than left to a default that a future version could change.

Fixed for the pilot: **`seed=0`, `lm_dropout=0.3`, `num_diffusion_samples=1`,
`esmc_precision="fp32"`, `set_kernel_backend(None)`, `device="mps"`.** The run is
recorded with these values and the `esm` package version. They are reported with any
number this pilot produces.

**MLX/Metal and MPS are not bit-identical to CUDA.** A re-run of this pilot against the
hosted endpoint, or on an NVIDIA GPU, may differ in low-order digits and could move a
borderline complex. That is disclosed, not hidden, and it is the reason the bands in P1,
P2 and P5 are bands rather than point predictions.

### What deliberately did NOT change

- **The three arms stay three**, and P5 stays a reported secondary, not a fourth
  ranking arm. Running locally removes a cost constraint, not a discipline.
- **The primary score stays mean peptide pLDDT**, and P1-P4 stand exactly as written.
  Nothing here is a second guess at a question the document already asked.
- **One fold per (allele, peptide) still means one.** Local compute is nearly free --
  the whole pilot is about 11 h -- and that makes this rule *easier* to break by
  accident, not less important. A re-fold of any of the 608 is reported if it happens.
