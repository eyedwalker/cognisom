# TESLA ranking test -- written 2026-11-28 BEFORE any AUPRC was computed

## What is being tested
The ranking the platform SHIPS, unchanged: MHCflurry `presentation_score`
descending, VAF as tiebreak (neoantigen_predictor.py `_rank`,
`ranking_basis == "presentation_score"`). TESLA supplies the peptides, so the
peptide-GENERATION half of the pipeline is not under test here; only the order.

## Data
Wells 2020 Table S4, sheet `master-bindings-selected`. 605 distinct (allele,
peptide) over 6 patients (1,2,3,10,12,16). Label = composite `VALIDATED`.
Per-patient base rates measured 2026-11-27: 9.3, 3.7, 13.4, 4.1, 4.5, 2.8%.
Median base rate 4.3%. Training overlap settled: 1 of 605, a processing decoy.

## Comparator
Table S5: 119 team-patient AUPRC rows, 25 teams, median 0.137.
Best team "owl" median 0.613, second "dove" 0.368.

## Pre-specified predictions
P1  Median per-patient AUPRC > 2x the median per-patient base rate (> 0.086).
    i.e. the shipped order carries real signal, not chance.
P2  Median per-patient AUPRC < 0.30. i.e. it does NOT approach the top teams.
P3  Of P1/P2 the risky one is the band itself: if the result lands outside
    [0.086, 0.30] the prediction is WRONG and gets reported as wrong.

## Secondary, also pre-specified
S1  Multiplying presentation by TUMOR_ABUNDANCE RAISES median per-patient
    AUPRC over presentation alone.
    CORRECTION, made before any score was computed: I first wrote that
    abundance is "the input the platform's expression_ranker exists to use".
    That is wrong -- expression_ranker.py builds Cell2Sentence gene sentences
    and has nothing to do with neoantigen ranking, and `_rank` uses
    presentation and VAF only. So the platform does NOT use expression here:
    S1 tests a CANDIDATE addition, not shipped behaviour, and a pass is a
    reason to build something, not a validation of something. Scored only on the 404/608 rows that have abundance,
    with presentation-alone recomputed on the SAME subset so the comparison
    is like-for-like.

## Rules fixed in advance
- Per-patient AUPRC, then median across the 6 patients. Never pooled: pooling
  across patients with different base rates and allele sets is a different,
  easier question.
- Patients 10/12/16 have 3-4 positives, so a single rank change moves them a
  long way. Report the spread, never the median alone.
- No threshold, weight, or transform gets adjusted after seeing a number.
  If the result is bad it is reported bad. (feedback_verify_against_ground_truth)
- `KIVEMSTSK` stays in: it is one row and its bias is against us.
