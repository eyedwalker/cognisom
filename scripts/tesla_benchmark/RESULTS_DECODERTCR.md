# Result: the DecoderTCR arm

Outcome of `PREREGISTRATION_DECODERTCR.md`, which was committed as `20fe1a3` **before the
scoring ran**. That document is unchanged; results do not get written back into a
pre-registration.

**All five predictions held.** DecoderTCR's HLA-conditioned peptide likelihood carries real
signal but does not reach MHCflurry's presentation score, and it agrees with that score
closely enough that the pre-registration's own criterion rules out an ensemble.

## The arms

605 distinct `(allele, peptide)`, 37 validated positives, 6 patients. Per-patient AUPRC,
median across patients, never pooled.

| arm | median AUPRC | per-patient range |
|---|---|---|
| **DecoderTCR PLL** (`pll_DecoderTCR-ESMC_300M`) | **0.1845** | 0.056 – 0.344 |
| **background percentile** | **0.0532** | 0.020 – 0.129 |
| **CONTROL** — MHCflurry presentation score, same rows | **0.2672** | 0.104 – 0.391 |

| patient | n | positives | base rate | PLL | percentile | CONTROL |
|---|---|---|---|---|---|---|
| 1 | 97 | 9 | 0.093 | 0.207 | 0.072 | 0.272 |
| 2 | 108 | 4 | 0.037 | 0.344 | 0.035 | 0.262 |
| 3 | 97 | 13 | 0.134 | 0.255 | 0.111 | 0.374 |
| 10 | 73 | 3 | 0.041 | 0.162 | 0.033 | 0.391 |
| 12 | 86 | 4 | 0.047 | 0.056 | 0.129 | 0.104 |
| 16 | 144 | 4 | 0.028 | 0.113 | 0.020 | 0.128 |
| | | | **median 0.044** | **0.1845** | **0.0532** | **0.2672** |

The spread is wide and is reported with the median, as the protocol requires: the PLL arm
beats the control in one patient of six (patient 2, 0.344 against 0.262, on 4 positives)
and loses in the other five. Delta against the control is **-0.0827**.

## Verdicts

| | prediction | band | result | verdict |
|---|---|---|---|---|
| **D1** | below MHCflurry's measured 0.267 | < 0.267 | 0.1845 | **HELD** |
| **D2** | above 2x the median base rate | > 0.086 | 0.1845 | **HELD** |
| **D3** | the band itself | [0.086, 0.267] | 0.1845 | **HELD** |
| **DS1** | the background percentile does not beat the raw PLL | — | 0.0532 vs 0.1845 | **HELD** |
| **DS2** | Spearman rho(PLL, presentation) exceeds 0.3 | > 0.3 | **+0.6146** | **HELD** |

### DS2 settles the ensemble question, in advance

The pre-registration stated the decision rule before the number existed: near-independence
would mean an ensemble is worth building, close agreement would mean the arm adds nothing.
Spearman rho is **+0.6146** — close agreement. **The pre-registered conclusion is therefore
that no ensemble should be built**, and building one now would be adding an arm after
seeing the result, which is exactly what the document exists to prevent.

### A secondary finding that was not pre-registered

`background_percentile` is **anti-correlated** with presentation score: Spearman rho
**-0.5388**. DS1 predicted the percentile would not beat the raw PLL. It did not predict
that normalising against 1,000 uniform AA20 draws per context would *invert* the signal,
leaving the percentile arm at 0.0532 against a median base rate of 0.0438 — essentially no
better than chance, and pointing the wrong way. Rank by the raw PLL; the percentile is
worse than useless for this task.

This is labelled post-hoc because it is. It changes no verdict above.

## What this does not license

`tcr.py pmhc-score` takes a peptide and an HLA and nothing else, so what it returns is an
HLA-conditioned likelihood — the tool labels every row *"not binding affinity or
probability"*. The receptor-conditioned command, `tcr-score`, needs paired V/J genes and
anchored junctions, and TESLA supplies no TCRs, so it cannot be run on this benchmark at
all. **Nothing here is evidence about T-cell recognition, and nothing here licenses wiring
DecoderTCR into the engine's TCR gate.** The pre-registration says so up front, before the
result was known.

## Provenance

`decodertcr@1.5.0:300M` (`DecoderTCR-ESMC_300M`), MLX/Metal backend, device `apple`,
float32, background mode uniform with 1,000 draws per context at seed 0. Checkpoint
SHA-256 `d4cdfe382c931a14b0aaadcb874a10fa4d5103ec7b229dd3db00eaf264399627`. 605 of 605
rows scored, 0 unresolved. Inference took 1.37 s: the 605 pairs reduce to 49 unique context
forwards, with 48,581 of 49,605 rows served from cache.

MLX/Metal is not bit-identical to the CUDA path, so a re-run elsewhere may differ in the
last digits. That is disclosed, not hidden.

## Reproducing it

The TESLA panel is **not** committed — Wells et al. 2020 is not open access and a table of
`(peptide, HLA)` is that paper's content in another shape. Build the panel from your own
copy of the label table, then:

```
python3 tcr.py pmhc-score --panel <605 rows> --background-mode uniform \
    --background-peptides 1000 --background-seed 0 --model esmc-300m \
    --precision float32 --device apple --out <dir>

TESLA_DECODERTCR_RESULTS=<dir>/results.csv \
    $HOME/.venvs/mhcflurry/bin/python scripts/tesla_benchmark/analysis_decodertcr.py
```

`analysis_decodertcr.py` imports the metric from `score.py` rather than reimplementing it,
refuses to run on the PWM fallback or if any pair silently falls back, and refuses if the
scored count is not 605, if `higher_is_better` is not set, or if the background draw count
is not the pre-registered 1,000. It needs the real MHCflurry predictor on Python 3.11;
`./venv` is 3.13 and falls back silently to a weaker scorer.
