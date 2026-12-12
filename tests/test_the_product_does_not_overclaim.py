"""Strings a reader would take as a measurement.

This is a research-use-only scientific tool. Its credibility rests on
never presenting a guess, a default or somebody else's published figure
as its own result.

The first guard in this file used to be one regex --
``>\\s*9\\d\\s*%\\s*(binding|accuracy)`` -- pinning the two exact strings
that had been wrong once. It matched **nothing on any page**, and could
not have matched the figures that were actually there: ``>97%
concordance``, ``F1 >99.7%``, ``85% PARP sensitivity detection``,
``100% sensitivity and specificity``. It missed ``96% accuracy`` for
want of a ``>`` and ``>99% accurate`` for want of the letter ``y``, and
its escape hatch was applied per line, so an attribution one line above
the claim did not count while an unrelated mention on the same line
excused anything. A lint matching zero lines is not a clean bill of
health; it is an untested assertion about the shape of a future mistake.

So the shape is no longer guessed. ``performance_claims`` finds any
number standing next to a performance word, and every claim it finds on
a public surface must be listed in ``REVIEWED_CLAIMS`` with its basis.
A new figure fails the suite until somebody records where it came from.

The basis is then checked rather than trusted: a figure recorded as
somebody else's must say so near where it appears, and one recorded as
ours must be scoped as *analytical* -- agreement with a source dataset's
own annotations, which is what this repository can show, and not
prediction of patient outcomes, which it cannot.

Two claims were removed rather than attributed, for the reason
``mad/agents.py`` already gives where it drops the same figure: it was
"a fixed string, not a measurement of this run or of anything
reproducible in the repo."
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DASHBOARD = REPO_ROOT / "cognisom" / "dashboard"
PAGES = DASHBOARD / "_pages"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def rendered_text(path: Path) -> str:
    """The text a reader is shown, still aligned to the file's lines.

    For a Python surface that is its string constants and nothing else,
    because a page's prose lives in its literals and its code does not
    reach a reader. This exists for a false positive that appeared the
    moment the surface list widened past the page files: ``R = 0.9`` at
    entity_3d.py is a macrophage's drawing radius, and reading it as a
    correlation coefficient would have had a geometry constant
    demanding a recorded basis. Docstrings are excluded for the same
    reason -- a note to the next developer is not a claim on a page.

    Line numbers are preserved so a failure still points somewhere, and
    so the attribution window stays a window over what is rendered. A
    run of implicitly concatenated literals collapses onto its first
    line, which keeps a claim and its attribution together rather than
    splitting them.
    """
    raw = path.read_text(encoding="utf-8")
    if path.suffix != ".py":
        return raw
    lines = [""] * (len(raw.splitlines()) + 2)
    tree = ast.parse(raw)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if (isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                docstrings.add(id(first.value))
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant)
                and isinstance(node.value, str)):
            continue
        if id(node) in docstrings:
            continue
        for i, piece in enumerate(node.value.splitlines() or [""]):
            ln = (node.lineno or 1) + i
            if ln < len(lines):
                lines[ln] = (lines[ln] + " " + piece).strip()
    return "\n".join(lines[1:])


def public_surfaces() -> list[Path]:
    """Every file that renders something a reader sees."""
    # Every module that renders something a stranger can read, not
    # just the page files: capabilities.py and methods.py GENERATE the
    # public ?page=roadmap and ?page=methods surfaces, and while they
    # were outside this list the retired k = 1.05 scaling figure
    # survived on the live roadmap page unseen by any guard.
    return [*sorted(DASHBOARD.glob("*.py")), *sorted(PAGES.glob("*.py"))]


# ── finding a performance number, whatever shape it takes ────────────

METRIC_WORDS = (
    "accuracy", "accurate", "concordance", "concordant", "sensitivity",
    "specificity", "precision", "recall", "f1", "auc", "auprc",
    "correlation", "ppv", "npv", "sens/spec", "agreement",
)
_METRIC = "|".join(METRIC_WORDS)

#: A percentage, or a bare decimal -- ``0.63``, ``0.9990`` -- which is how
#: a correlation or an F1 is written.
_NUMBER = r"(?:[<>~=]{0,2}\s*\d{1,3}(?:\.\d+)?\s*%|\b0\.\d+\b)"

#: The gap may not cross a comma, a quote or a bracket. Without that, a
#: widget default (``st.number_input("Accuracy", 0.0, 1.0, 0.85)``) and a
#: DataFrame column of already-attributed reference values both read as
#: claims, and 46 of the first 65 hits were plot coordinates and CSS.
_GAP = r"[^.;|,\"'()\[\]{}]{0,40}?"

#: ``r=0.9998`` carries no metric word at all. Restricted to values from
#: 0.9 up, because that is the shape of a correlation quoted as an
#: achievement -- ``const r = v * D * 0.5`` is a radius, not a claim.
_CORRELATION = r"\br\s*=\s*[-−]?0?\.9\d*"

CLAIM = re.compile(
    rf"(?:{_NUMBER}{_GAP}(?:{_METRIC})|(?:{_METRIC}){_GAP}{_NUMBER}"
    rf"|{_CORRELATION})",
    re.I,
)

#: f-string interpolations are stripped before scanning: a number that
#: arrives through ``{conc.rate:.0%}`` is computed, and a computed figure
#: is a measurement by construction. Also clears braced CSS blocks.
INTERPOLATION = re.compile(r"\{[^{}]*\}")


def canonical(matched: str) -> str:
    return re.sub(r"\s+", " ", matched).strip().lower()


def performance_claims(text: str) -> list[tuple[int, str]]:
    """Every (line number, canonical claim) in ``text``."""
    found = []
    for n, line in enumerate(text.splitlines(), 1):
        bare = INTERPOLATION.sub(" ", line)
        for m in CLAIM.finditer(bare):
            found.append((n, canonical(m.group(0))))
    return found


# ── the review list ──────────────────────────────────────────────────

MEASURED_HERE = "measured_here"
#: Our figure, on a third party's open benchmark. Distinct from
#: MEASURED_HERE because the thing a reader will mistake it for is
#: different: not clinical performance, but a leaderboard placement. So
#: the scoping it has to carry is different too -- see
#: test_a_benchmark_figure_says_what_it_is_not.
BENCHMARKED = "benchmarked"
PUBLISHED_ELSEWHERE = "published_elsewhere"
DEFINITION = "definition"

#: (file, claim) -> (basis, where the number comes from).
REVIEWED_CLAIMS: dict[tuple[str, str], tuple[str, str]] = {
    ("app.py", "r=0.9998"): (
        MEASURED_HERE,
        "TMB against the SU2C cohort's own reported TMB_NONSYNONYMOUS, "
        "n=427; reproduced by tests/test_su2c_validation.py",
    ),
    ("app.py", "100% sens/spec"): (
        MEASURED_HERE,
        "HRD detection over the real 429, ground truth read from the MAF's "
        "Hugo_Symbol and Variant_Classification independently of the "
        "pipeline; tests/test_su2c_validation.py",
    ),
    # Found the day public_surfaces() widened past the page files:
    # capabilities.py GENERATES ?page=roadmap, so this figure had been
    # on a live public surface with no recorded basis. The row itself
    # was already written to the standard this guard asks for.
    ("capabilities.py", "auprc of 0.267"): (
        BENCHMARKED,
        "median per-patient AUPRC over the TESLA consortium's 608 "
        "peptide-MHC pairs (Wells 2020), pinned at "
        "tests/test_tesla_ranking_benchmark.py:32. The comparator is "
        "0.134, the median of the five teams scored on all six "
        "patients, which is the only like-for-like set; the pooled "
        "0.137 across all 101 scored team-patient rows is NOT "
        "like-for-like, because most teams were scored on fewer than "
        "six patients",
    ),
    ("39_pipeline_guide.py", "r=0.9998"): (
        MEASURED_HERE, "same SU2C analytical study as app.py"),
    ("39_pipeline_guide.py", "100% sens/spec"): (
        MEASURED_HERE, "same SU2C analytical study as app.py"),
    ("41_investors.py", "r=0.9998"): (
        MEASURED_HERE, "same SU2C analytical study as app.py"),
    ("41_investors.py", "100% sensitivity"): (
        MEASURED_HERE, "same SU2C analytical study as app.py"),
    ("36_validation_demo.py", "100% sens/spec"): (
        MEASURED_HERE,
        "replaced '85% PARP sensitivity detection', whose 0.85 was a seeded "
        "cell line's parp_sensitivity parameter in library/seed_data.py and "
        "never a detection rate",
    ),

    ("36_validation_demo.py", "f1 > 0.9990"): (
        PUBLISHED_ELSEWHERE, "Parabricks DeepVariant on NA12878, published"),
    ("36_validation_demo.py", "f1 > 0.9950"): (
        PUBLISHED_ELSEWHERE, "Parabricks DeepVariant on NA12878, published"),
    ("39_pipeline_guide.py", "f1 >99.7%"): (
        PUBLISHED_ELSEWHERE, "DeepVariant's own GIAB figures"),
    ("39_pipeline_guide.py", "f1 >99.2%"): (
        PUBLISHED_ELSEWHERE, "DeepVariant's own GIAB figures"),
    ("39_pipeline_guide.py", "accuracy:** >97%"): (
        PUBLISHED_ELSEWHERE,
        "OptiType's published HLA typing concordance. Cognisom does not run "
        "OptiType -- the same page records its own status as a placeholder",
    ),
    ("39_pipeline_guide.py", "auc >0.95"): (
        PUBLISHED_ELSEWHERE, "MHCflurry, O'Donnell 2020"),

    ("39_pipeline_guide.py", "= 99.9% accuracy"): (
        DEFINITION, "Q30 is defined as a 1-in-1000 error rate; arithmetic"),
    ("39_pipeline_guide.py", "= 99% accuracy"): (
        DEFINITION, "Q20 is defined as a 1-in-100 error rate; arithmetic"),
}

#: Window, in lines either side, in which the basis must be visible. The
#: investor card puts "Analytical" four lines under its r=0.9998.
WINDOW = 5

ATTRIBUTION_MARKERS = {
    PUBLISHED_ELSEWHERE: ("as published", "not revalidated", "published",
                          "typically achieve"),
    MEASURED_HERE: ("analytical",),
    BENCHMARKED: ("not a leaderboard placement",),
    DEFINITION: (),
}


def _window(lines: list[str], n: int) -> str:
    return " ".join(lines[max(0, n - 1 - WINDOW):n + WINDOW]).lower()


# ── the guard ────────────────────────────────────────────────────────

def test_every_performance_number_on_a_public_surface_has_been_reviewed():
    """The guard the old regex could not be. Nineteen figures stand on
    these pages; its pattern matched none of them."""
    unreviewed = []
    for path in public_surfaces():
        for n, claim in performance_claims(rendered_text(path)):
            if (path.name, claim) not in REVIEWED_CLAIMS:
                unreviewed.append(f"{path.name}:{n}: {claim!r}")

    assert not unreviewed, (
        "performance figures with no recorded basis -- add them to "
        "REVIEWED_CLAIMS with where the number came from, or take them "
        "off the page:\n  " + "\n  ".join(unreviewed))


def test_no_reviewed_claim_has_quietly_disappeared():
    """An allowlist nobody prunes becomes permission to say anything.
    If a claim is gone from the pages, its entry goes too."""
    live = {(p.name, c) for p in public_surfaces()
            for _n, c in performance_claims(rendered_text(p))}
    stale = sorted(k for k in REVIEWED_CLAIMS if k not in live)

    assert not stale, (
        "REVIEWED_CLAIMS entries matching nothing on any page; delete "
        f"them: {stale}")


def test_a_figure_borrowed_from_a_publication_says_so_where_it_appears():
    """Recording a claim as somebody else's is not enough -- the reader
    has to be told. This is what makes the basis a check and not a
    comment."""
    silent = []
    for path in public_surfaces():
        lines = rendered_text(path).splitlines()
        for n, claim in performance_claims("\n".join(lines)):
            entry = REVIEWED_CLAIMS.get((path.name, claim))
            if entry is None or entry[0] != PUBLISHED_ELSEWHERE:
                continue
            window = _window(lines, n)
            if not any(m in window
                       for m in ATTRIBUTION_MARKERS[PUBLISHED_ELSEWHERE]):
                silent.append(f"{path.name}:{n}: {claim!r}")

    assert not silent, (
        "someone else's published figure presented with no attribution "
        f"within {WINDOW} lines:\n  " + "\n  ".join(silent))


def test_our_own_figures_are_scoped_as_analytical():
    """The SU2C numbers are real, and they are agreement with the
    cohort's own annotations -- not outcome prediction. The page has to
    say which, because 1.00/1.00 reads as clinical performance."""
    unscoped = []
    for path in public_surfaces():
        lines = rendered_text(path).splitlines()
        for n, claim in performance_claims("\n".join(lines)):
            entry = REVIEWED_CLAIMS.get((path.name, claim))
            if entry is None or entry[0] != MEASURED_HERE:
                continue
            if "analytical" not in _window(lines, n):
                unscoped.append(f"{path.name}:{n}: {claim!r}")

    assert not unscoped, (
        "our own figure with no 'analytical' scoping within "
        f"{WINDOW} lines:\n  " + "\n  ".join(unscoped))


def test_a_benchmark_figure_says_what_it_is_not():
    """A good benchmark number invites exactly one misreading.

    0.267 against a field median of 0.134 reads as sixth place out of
    25 unless the page says otherwise -- and it is not a placement at
    all: the teams called their own variants from WES and RNA-seq while
    the consortium handed us the peptide list, so the comparison covers
    the ranking step and nothing upstream of it. A basis of BENCHMARKED
    with no such sentence beside the figure is the overclaim this basis
    exists to prevent, so it is checked rather than recorded.
    """
    unqualified = []
    for path in public_surfaces():
        lines = rendered_text(path).splitlines()
        for n, claim in performance_claims("\n".join(lines)):
            entry = REVIEWED_CLAIMS.get((path.name, claim))
            if entry is None or entry[0] != BENCHMARKED:
                continue
            if not any(m in _window(lines, n)
                       for m in ATTRIBUTION_MARKERS[BENCHMARKED]):
                unqualified.append(f"{path.name}:{n}: {claim!r}")

    assert not unqualified, (
        "a benchmark figure presented without saying it is not a "
        f"leaderboard placement, within {WINDOW} lines:\n  "
        + "\n  ".join(unqualified))


def test_every_basis_in_use_is_one_a_test_checks():
    """A basis nobody checks is a comment, which is what this file
    replaced. DEFINITION is deliberately unchecked -- it marks a figure
    that is true by construction, like a voxel count -- so it is named
    here rather than left to look like an oversight."""
    checked = {PUBLISHED_ELSEWHERE, MEASURED_HERE, BENCHMARKED}
    unchecked = {DEFINITION}
    in_use = {basis for basis, _why in REVIEWED_CLAIMS.values()}

    assert in_use <= checked | unchecked, (
        f"basis values with no test behind them: {sorted(in_use - checked - unchecked)}")
    assert set(ATTRIBUTION_MARKERS) == checked | unchecked, (
        "ATTRIBUTION_MARKERS and the declared basis values have drifted apart")


# ── teeth ────────────────────────────────────────────────────────────

OLD_PATTERN = re.compile(r">\s*9\d\s*%\s*(binding|accuracy)", re.I)

MISSED_BY_THE_OLD_REGEX = [
    "**Accuracy:** >97% concordance with serological typing.",
    "- Higher accuracy (F1 >99.7% for SNPs on GIAB benchmark)",
    "85% PARP sensitivity detection<br>",
    "HRD detection 100% sensitivity and specificity.",
    "75% concordance, 0.63 IC50 correlation<br>",
    "96% accuracy on the held-out set",          # no '>'
    ">99% accurate across alleles",              # 'accurate', not 'accuracy'
    "binding prediction accuracy of 0.94",       # decimal, not a percentage
    "TMB r=0.9998 vs reported values",           # no metric word at all
]


@pytest.mark.parametrize("line", MISSED_BY_THE_OLD_REGEX)
def test_the_detector_catches_what_the_old_regex_missed(line):
    assert performance_claims(line), f"not detected: {line!r}"
    assert not OLD_PATTERN.search(line), (
        "this example is supposed to demonstrate the old blind spot, but "
        f"the old pattern catches it: {line!r}")


@pytest.mark.parametrize("line", [
    'legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),',
    'controls.dampingFactor = 0.05;',
    'const r = cellRadius + 0.5;',
    'accuracy = st.number_input("Accuracy", 0.0, 1.0, 0.85)',
    'annotation_text="PR threshold (-30% diameter = 0.343 volume)")',
    '.bar-fill {{ height:100%;background:linear-gradient(90deg,#00d4aa); }}',
    'st.metric("Board Agreement", f"{decision.confidence:.0%}")',
])
def test_the_detector_does_not_flag_code_that_claims_nothing(line):
    """A lint that cries wolf gets an allowlist entry per plot, and then
    it is an allowlist of everything."""
    assert not performance_claims(line), f"false positive: {line!r}"


def test_the_two_strings_that_were_wrong_once_are_still_absent():
    """The home page said ">90% accuracy" and the investor page ">90%
    binding prediction accuracy". Kept as an explicit pin because that is
    this file's original purpose."""
    for path in public_surfaces():
        text = _text(path).lower()
        assert ">90% accuracy" not in text, path.name
        assert ">90% binding" not in text, path.name


# ── the model card the claims rest on ────────────────────────────────

def test_the_model_card_still_says_it_was_never_revalidated():
    """If this ever stops being true the strings above may change. Until
    then they may not."""
    from cognisom.mad.model_cards import MHCFLURRY_PREDICTOR_CARD as card

    assert card.validation_metrics.get("in_repo_validation") == 0.0
    assert "not reproduced by any test" in " ".join(
        card.known_limitations).lower()


def test_a_published_benchmark_is_labelled_as_published():
    """The pipeline guide may quote MHCflurry's AUC -- it is a technical
    explainer and the number is real. It must say whose number it is."""
    text = _text(PAGES / "39_pipeline_guide.py")
    assert "AUC >0.95" in text
    window = text[text.index("AUC >0.95"):text.index("AUC >0.95") + 240]
    assert "as published" in window and "not revalidated" in window


# ── the claims that were removed, not attributed ─────────────────────

def test_the_iedb_concordance_string_is_gone_from_every_surface():
    """"75% concordance" described the PWM fallback scorer -- the module
    that defines it calls it "Less accurate (~75% IEDB concordance)" --
    and model_cards carries it as a known limitation. The validation page
    showed it under "Clinical Validation Pathway" as an achieved result.

    It is also no longer producible: an unreachable IEDB now yields None
    rather than a number, so nothing in the repository computes a 75%.
    `mad/agents.py` dropped the identical string first, saying it "was a
    fixed string, not a measurement of this run or of anything
    reproducible in the repo."
    """
    for path in public_surfaces():
        text = _text(path)
        assert "75% concordance" not in text, path.name
        assert "0.63 IC50 correlation" not in text, path.name


def test_no_surface_claims_a_parp_detection_rate():
    """"85% PARP sensitivity detection" took 0.85 from a seeded cell
    line's `parp_sensitivity` field -- a drug-response parameter on one
    library entity, not a rate at which anything is detected."""
    for path in public_surfaces():
        assert "PARP sensitivity detection" not in _text(path), path.name


# ── the column that invited a decision ───────────────────────────────

def test_the_completeness_score_is_not_labelled_confidence():
    """_estimate_confidence's own docstring: it scores "how complete the
    INPUT was -- not how accurate the output is", and its seven weights
    are recorded as illustrative. Beside a PFS in months, a column
    headed Confidence reads as the probability the prediction holds."""
    text = _text(PAGES / "28_digital_twin.py")
    assert '"Confidence":' not in text
    assert '"Input Completeness"' in text
    assert "Not the probability" in text or "NOT the probability" in text


def test_the_simulator_still_describes_that_score_the_same_way():
    """The rename is only honest while the thing being renamed is still
    an input-completeness score."""
    from cognisom.genomics.treatment_simulator import PARAMETER_PROVENANCE

    entry = next(p for p in PARAMETER_PROVENANCE
                 if p.name == "confidence_weights")
    assert entry.status == "illustrative"
    assert "not how accurate" in entry.basis.lower()


def test_the_board_metric_says_what_it_measures():
    """A different construction from the simulator's: hardcoded
    per-agent priors plus a consensus bonus. Agreement, not confidence."""
    text = _text(PAGES / "37_mad_agent.py")
    assert '"Board Agreement"' in text
    assert 'st.metric("Confidence"' not in text


def test_the_board_confidence_is_still_a_heuristic():
    """Pins the construction the label describes: fixed priors, a
    consensus adjustment, and a gap bonus -- nothing fitted."""
    source = _text(REPO_ROOT / "cognisom" / "mad" / "board.py")
    block = source[source.index("def _compute_confidence"):]
    block = block[:block.index("def _generate_rationale")]
    assert "0.10" in block and "0.15" in block
    assert "sum(o.confidence for o in opinions) / len(opinions)" in block
