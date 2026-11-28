"""The platform's target ranking, scored against the TESLA benchmark.

WHAT THIS IS. The first external test of the TARGETING side of the
platform. Every earlier external test
([[project_first_external_validation]], the four tests in
``cognisom/validation/``) judged the simulation's biology -- hypoxia,
MHC-I, expression correlation. None of them asked the question the
neoantigen page actually answers: of a patient's candidate peptides,
which ones are worth targeting? That question has a public answer.

THE BENCHMARK. Wells 2020, Cell 183:818, PMID 33038342,
doi 10.1016/j.cell.2020.09.015 -- the TESLA consortium. 25 teams
ranked neoantigen candidates for 6 tumours; the consortium then tested
the peptides for T-cell recognition and published per-team AUPRC.
Table S4 holds 608 peptide-MHC pairs with a composite ``VALIDATED``
label (37 positives, 6.1%); Table S5 holds 101 scored team-patient
AUPRC rows over 25 teams.

Supplement files are free on Elsevier's CDN (the article itself is not
open access). ``scripts/tesla_benchmark/`` re-downloads and re-derives
every number below from them. The peptide-level table is deliberately
NOT committed: redistributing a non-open-access supplement is not ours
to do, and nothing here needs it.

WHAT WAS RANKED, AND BY WHAT. The ranking the platform ships,
unchanged and uninspected beforehand: MHCflurry ``presentation_score``
descending, through the same ``predict_binding_batch`` entry the
neoantigen predictor calls, ordered the way ``_rank`` orders it when
``ranking_basis == "presentation_score"``. No parameter was fitted,
and nothing was adjusted after a number was seen.

TRAINING OVERLAP, SETTLED FIRST. Of 605 distinct TESLA peptides
exactly 1 appears in any MHCflurry 2.0 training set, and that one
(``KIVEMSTSK``) is in the PROCESSING set as a decoy -- labelled
not-presented, then validated by TESLA -- so it biases against us. A
500/500 positive control and the presence of all 13 TESLA alleles among
the 247 training alleles prove the matcher was not vacuous. The
held-out claim is defensible.

THE PREDICTION, WRITTEN BEFORE ANY SCORE WAS COMPUTED (2026-11-28).

  P1  Median per-patient AUPRC > 0.086 (twice the 4.3% median base
      rate): the shipped order carries real signal.          HELD 0.267
  P2  Median per-patient AUPRC < 0.30: it does not approach the top
      teams.                                                 HELD 0.267
  S1  presentation x TUMOR_ABUNDANCE beats presentation alone.
                                        REFUTED -- 0.151 against 0.303

S1 is reported refuted rather than rescued. The naive product is
dominated by abundance's dynamic range, and a log transform would very
likely fix it -- which is exactly why fitting one here would be
worthless. A rescue needs a cohort this one cannot provide: Table S7's
independent set has 4 positives.

THE LIMIT THAT MATTERS MOST, and it is not a small one. **The 25 teams
solved a harder problem than this test poses.** They started from WES
and RNA-seq and had to CALL the variants, predict the peptides and
rank them. TESLA handed us the peptide list, so this measures the
ranking step alone. A placement on their leaderboard is therefore NOT
a like-for-like claim to have beaten 20 of 25 teams, and must never be
written that way. It is evidence about one component.

Two further limits. Six patients, with 3 to 13 positives each: patient
10 carries 3, so one rank change moves it a long way, and the per-patient
spread (0.103 to 0.391) is the honest width. And the discriminating
power here is MHCflurry's, not the simulation's -- what belongs to this
platform is the choice of score, the pipeline that produces the
candidates, and the decision to rank on presentation rather than
affinity.

That last decision is NOT established by this test. See
PRESENTATION_VS_AFFINITY below: the median prefers presentation, four
of six patients prefer raw affinity. With six patients the two are
indistinguishable, and the comment in ``neoantigen_predictor._rank``
that argues for presentation rests on MHCflurry's documentation and on
cross-allele comparability, not on this result.

WHAT IS NEW AND DOES NOT DEPEND ON ANY OF THAT. Ranking by the
MEASURED binding affinity -- the assay, not a prediction -- is WORSE
than ranking by predicted presentation, on the same 503 rows: 0.116
against 0.270. A perfect binding predictor would rank targets worse
than the model we ship. That is the quantitative form of "binding is
necessary and far from sufficient", and it is measured from the
consortium's own table rather than quoted from its discussion.
"""

from __future__ import annotations

from statistics import median
from typing import Dict, List, Optional, Sequence

#: Source of the benchmark, read and parsed directly.
TESLA_SOURCE = (
    "Wells 2020, Cell 183:818, PMID 33038342, "
    "doi 10.1016/j.cell.2020.09.015 (TESLA consortium); Table S4 "
    "(608 peptide-MHC pairs, 37 validated) and Table S5 (101 scored "
    "team-patient AUPRC rows, 25 teams), parsed from the publisher's "
    "supplement"
)

#: The patients in Table S4. Not 1-6.
PATIENTS = ("1", "2", "3", "10", "12", "16")

#: Per-patient (rows, positives) in Table S4, measured.
CLASS_BALANCE: Dict[str, tuple] = {
    "1": (97, 9), "2": (108, 4), "3": (97, 13),
    "10": (73, 3), "12": (89, 4), "16": (144, 4),
}

#: Per-patient AUPRC of the shipped ranking (presentation_score desc).
SHIPPED_AUPRC: Dict[str, float] = {
    "1": 0.272, "2": 0.262, "3": 0.374,
    "10": 0.391, "12": 0.103, "16": 0.128,
}

#: Median per-patient AUPRC of the shipped ranking.
SHIPPED_MEDIAN = 0.267

#: Pooled median of all 101 scored team-patient rows in Table S5.
TESLA_POOLED_MEDIAN = 0.137

#: Team medians from Table S5, best first. Most teams were scored on
#: FEWER than 6 patients, so the pooled median and a placement against
#: it are not like-for-like; ALL_SIX_* below is the comparable set.
TEAM_MEDIANS = (
    ("owl", 0.613, 6), ("dove", 0.368, 3), ("heron", 0.312, 5),
    ("swallow", 0.273, 4), ("surfbird", 0.270, 5), ("bittern", 0.249, 5),
    ("anhinga", 0.245, 3), ("pigeon", 0.243, 3), ("hummingbird", 0.227, 3),
    ("merlin", 0.213, 6), ("satinbirds", 0.189, 1), ("ostrich", 0.189, 3),
    ("cuckoo", 0.165, 3), ("falcon", 0.134, 6), ("penguin", 0.132, 3),
    ("goose", 0.126, 4), ("auklet", 0.126, 4), ("eagle", 0.114, 6),
    ("parrot", 0.114, 3), ("crane", 0.104, 5), ("secretarybird", 0.076, 2),
    ("oriole", 0.075, 6), ("hawk", 0.060, 5), ("stork", 0.046, 4),
    ("drongos", 0.041, 3),
)

#: Teams scored on all 6 patients, the only like-for-like comparison.
ALL_SIX_TEAMS = tuple(t for t in TEAM_MEDIANS if t[2] == 6)
ALL_SIX_MEDIAN_OF_MEDIANS = 0.134

#: Alternative orderings, same rows, same method. Each is a median of
#: per-patient AUPRC. An affinity in nM is negated before ranking:
#: lower nM is a better binder, and ranking it ascending by mistake
#: produces the anti-ranking, which scores BELOW the base rate.
ALTERNATIVE_MEDIANS: Dict[str, float] = {
    "presentation_score": 0.267,       # what ships
    "mhcflurry_affinity_nm": 0.233,    # what shipped before 2026-11
    "netmhcpan_affinity_nm": 0.201,    # TESLA's own supplied prediction
    "measured_affinity_nm": 0.116,     # the ASSAY, on its 503 rows
}

#: Presentation against measured affinity on the SAME 503 rows, so the
#: comparison is not confounded by which rows carry an assay value.
LIKE_FOR_LIKE_503 = {"presentation": 0.270, "measured_affinity": 0.116}

#: Per-patient winner between presentation and raw affinity. The median
#: prefers presentation; four of six patients prefer affinity.
PRESENTATION_VS_AFFINITY: Dict[str, str] = {
    "1": "affinity", "2": "presentation", "3": "affinity",
    "10": "affinity", "12": "affinity", "16": "presentation",
}

#: Positives captured in the top k per patient, summed over 6 patients,
#: out of 37. This is the number a vaccine design cares about: a panel
#: picks tens of peptides, not hundreds.
TOP_K_RECALL: Dict[int, int] = {5: 9, 10: 14, 20: 20}
TOTAL_POSITIVES = 37

#: Pre-specified band for the primary prediction.
P1_FLOOR = 0.086
P2_CEILING = 0.30


def top_k_precision(k: int, n_patients: int = 6) -> float:
    """Precision of a k-per-patient panel, against a 6.1% base rate."""
    return TOP_K_RECALL[k] / (k * n_patients)


def top_k_enrichment(k: int, n_patients: int = 6) -> float:
    """How many times the base rate a k-per-patient panel achieves."""
    rows = sum(n for n, _ in CLASS_BALANCE.values())
    base = TOTAL_POSITIVES / rows
    return top_k_precision(k, n_patients) / base


def teams_above(score: float = SHIPPED_MEDIAN) -> int:
    """Teams whose median beats `score`, over all 25 regardless of n."""
    return sum(1 for _, m, _ in TEAM_MEDIANS if m > score)


def all_six_teams_above(score: float = SHIPPED_MEDIAN) -> int:
    """Teams scored on all 6 patients whose median beats `score`."""
    return sum(1 for _, m, _ in ALL_SIX_TEAMS if m > score)


def verdict(shipped: Optional[Sequence[float]] = None) -> Dict[str, object]:
    """Judge the pre-specified predictions against measured AUPRC.

    Takes the per-patient values so a re-run can be judged by the same
    rules rather than compared with the stored medians by eye.
    """
    values: List[float] = (
        list(shipped) if shipped is not None
        else [SHIPPED_AUPRC[p] for p in PATIENTS]
    )
    med = float(median(values))
    p1 = med > P1_FLOOR
    p2 = med < P2_CEILING
    return {
        "median_auprc": med,
        "spread": (min(values), max(values)),
        "n_patients": len(values),
        "P1_beats_twice_base_rate": p1,
        "P2_below_top_teams": p2,
        "prespecified_band_held": p1 and p2,
        "teams_above_of_25": teams_above(med),
        "all_six_teams_above": all_six_teams_above(med),
        "beats_the_assay": med > LIKE_FOR_LIKE_503["measured_affinity"],
        "source": TESLA_SOURCE,
        "limit": (
            "The 25 teams started from raw sequencing and had to call "
            "variants and predict peptides; this test supplies the "
            "peptides and measures the ranking step alone. Not a "
            "like-for-like leaderboard placement."
        ),
    }
