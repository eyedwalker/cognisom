# DecoderTCR arm -- written 2026-12-10 BEFORE any DecoderTCR score was joined to a label

A third comparator on the SAME 605 rows and the SAME protocol as
`PREREGISTRATION.md`. That document is unchanged and its P1/P2/P3 stand.

## Why this is a weaker test than it first looked, stated before running it

DecoderTCR is a TCR-peptide-MHC model, and TESLA's `validated` is measured
T-cell recognition, so the two looked like a match. They are not, for the
command that TESLA's columns can actually feed. `tcr.py pmhc-score` takes
`peptide,hla` and nothing else, and every row it writes is labelled by the
tool itself:

> Uncalibrated DecoderTCR peptide log probability conditioned on HLA alone;
> not binding affinity or probability

With no TCR in the input this is a PRESENTATION-like quantity. The
receptor-conditioned command is `tcr-score`, which needs paired V/J genes and
anchored junctions; TESLA supplies no TCRs, so it cannot be run here at all.

So this arm asks a narrower question: **does a general protein language
model's HLA-conditioned peptide likelihood rank validated neoantigens better
than a presentation predictor trained for the job?** It is NOT a test of
T-cell recognition, and a pass would not license wiring DecoderTCR into the
engine's TCR gate.

## What is run
`tcr.py pmhc-score --panel <605 rows> --background-mode uniform`, DecoderTCR
1.5.0 `300M` via the MLX/Metal backend, float32, on an Apple M5 Max.
Score = `pll_DecoderTCR-ESMC_300M`, higher ranks higher.
One run. The panel is built from `labels.tsv` by `(allele, peptide)` only, so
no label is in scope at scoring time.

## Pre-specified predictions
- **D1.** Median per-patient AUPRC is **below 0.267**, MHCflurry
  `presentation_score`'s measured value. A generic likelihood should not beat
  a predictor trained on eluted-ligand mass spec at that predictor's own task.
- **D2.** Median per-patient AUPRC is **above 0.086** (2x the 4.3% median base
  rate). It should still carry real signal, because peptide likelihood given
  an HLA is genuinely informative about presentation.
- **D3.** The risky claim is the band: outside **[0.086, 0.267]** the
  prediction is WRONG and is reported wrong. Above 0.267 is the interesting
  failure -- it would mean a model that never saw a mass-spec ligand beats one
  that trained on them, and that result gets reported as the headline.

## Secondary, also pre-specified
- **DS1.** `background_percentile` (length-matched against 1,000 uniform AA20
  draws per context, seed 0) does **not** beat the raw PLL on median
  per-patient AUPRC. Length normalisation should not be where the signal is.
- **DS2.** Rank-correlating DecoderTCR PLL with MHCflurry `presentation_score`
  over the 605 rows gives Spearman **rho > 0.3**. If the two are near-
  independent, an ensemble is worth building; if they agree closely, this arm
  adds nothing and that is the finding.

## Rules fixed in advance
- Identical protocol to `PREREGISTRATION.md`: per-patient AUPRC, median across
  the 6 patients, never pooled; report the spread, never the median alone.
- 605 distinct `(allele, peptide)`. The 3 duplicate pairs resolve to one row
  each; all three are patient 12 and all three agree on their label, so no
  label is lost.
- The checkpoint, precision, device and backend above are part of the claim.
  MLX/Metal is not bit-identical to the CUDA path, so a re-run elsewhere may
  differ in the last digits; that is disclosed, not hidden.
- No threshold, weight or transform is adjusted after seeing a number. The
  300M model is the one pre-registered; 600M and 6B results, if ever run, are
  a SEPARATE pre-registration and not a second attempt at this one.
- If this arm loses to MHCflurry, that is the expected outcome and it is
  reported in one line, not buried.
