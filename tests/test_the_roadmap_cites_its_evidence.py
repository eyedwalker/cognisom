"""The public roadmap cannot claim more than the repository shows.

``/?page=roadmap`` tells anyone who visits what Cognisom simulates, what it
only partly does, and what it does not do yet. A page like that drifts
toward generosity: a capability gets marked done on the strength of a
sentence, and nobody re-reads it when the code underneath changes.

So the page is generated from ``cognisom/dashboard/capabilities.py`` and
this file holds the rules: a row marked BUILT must name its evidence, the
evidence must exist in the repository, and a PARTIAL row must say what
limits it. When a capability lands, the honest move is to add its test to
the row and flip the status.

The two public pages are also RENDERED here, not just parsed: the roadmap
must show both videos and every layer, and the Bio-USD page must run its
own example through the real validator and print a conforming verdict --
because that page tells strangers the code works.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cognisom.dashboard.capabilities import (
    ABSENT, BUILT, LAYERS, PARTIAL, STATUSES, TARGETS, all_rows, counts,
)

REPO = Path(__file__).resolve().parent.parent
PAGES = REPO / "cognisom" / "dashboard" / "_pages"
ROADMAP = PAGES / "44_roadmap.py"
BIOUSD = PAGES / "45_biousd.py"


def _ids():
    return [f"{layer.title}: {row.name}" for layer, row in all_rows()]


@pytest.mark.parametrize("layer,row", all_rows(), ids=_ids())
def test_a_built_row_names_evidence_that_exists(layer, row):
    if row.status != BUILT:
        pytest.skip("only BUILT rows must cite evidence")
    assert row.evidence, (
        f"{row.name!r} is marked built but cites no test or script. Add the "
        "evidence, or mark it partial -- do not leave the claim unbacked.")
    missing = [p for p in row.evidence if not (REPO / p).is_file()]
    assert not missing, (
        f"{row.name!r} cites files that are not in the repository: {missing}")


def test_every_cited_file_exists_whatever_the_status():
    missing = [(row.name, p) for _, row in all_rows()
               for p in row.evidence if not (REPO / p).is_file()]
    assert not missing, missing


def test_a_partial_row_says_what_limits_it():
    silent = [row.name for _, row in all_rows()
              if row.status == PARTIAL and not row.note.strip()]
    assert not silent, (
        f"partial rows with no note: {silent}. 'Partial' with no reason "
        "reads as 'nearly done', which is the claim this page must not make.")


def test_statuses_are_the_known_three_and_the_counts_add_up():
    assert {row.status for _, row in all_rows()} <= set(STATUSES)
    n = counts()
    assert sum(n.values()) == len(all_rows())
    # The page is not a brochure: there must be gaps on it.
    assert n[ABSENT] > 0 and n[PARTIAL] > 0


def test_no_row_appears_twice():
    names = [row.name for _, row in all_rows()]
    assert len(names) == len(set(names))


def test_there_are_targets_and_each_says_why_it_matters():
    assert len(TARGETS) >= 3
    for title, body in TARGETS:
        assert title.strip() and len(body) > 60, title


def test_both_pages_are_reachable_without_an_account():
    app = (REPO / "cognisom" / "dashboard" / "app.py").read_text()
    # The public routes are one table, served by one membership test
    # (it was an == chain per route until the cells page made three).
    assert '_query.get("page") in _PUBLIC_PAGES' in app
    for route, page in (("roadmap", ROADMAP), ("biousd", BIOUSD)):
        assert f'"{route}": ("{page.name}"' in app, route
        assert "streamlit_page_gate" not in page.read_text(), (
            f"{page.name} is public; it must not call the login gate")


# ── rendered, not just parsed ────────────────────────────────────────

def _render(path: Path):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(path), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _all_markdown(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_the_roadmap_renders_both_videos_and_every_layer():
    at = _render(ROADMAP)
    assert len(at.get("video")) == 2, "both demo videos belong on the roadmap"
    text = _all_markdown(at)
    for layer in LAYERS:
        assert layer.title in text, layer.title
        for row in layer.rows:
            assert row.name in text, row.name
    # Every built row's evidence is linked, so a visitor can open the test.
    for _, row in all_rows():
        for p in row.evidence:
            assert f"cognisom/blob/main/{p}" in text, p


def test_the_biousd_page_runs_its_own_example_and_it_conforms():
    at = _render(BIOUSD)
    code = "\n".join(c.value for c in at.code)
    assert "CONFORMS to Bio-USD" in code, (
        "the page's first example did not produce a conforming file when "
        "the page ran it")
    assert "DOES NOT CONFORM" not in code
    assert not at.error, [e.value for e in at.error]


def test_the_biousd_page_shows_the_spec_the_validator_uses():
    from cognisom.biousd import standard as biousd
    at = _render(BIOUSD)
    spec = biousd.render_spec_markdown()
    assert spec in _all_markdown(at), (
        "the page must render the generated specification verbatim, not a "
        "copy that can drift from vocabulary.py")


# ── the citation has to be worth something ───────────────────────────
#
# The checks above establish that a Built row names a file and that the
# file is there. That is weaker than it looks, and an outside reviewer
# spotted the shape of the gap: nothing stopped a row's evidence column
# from pointing at something that does not test anything. The build does
# refuse a Built row with no citation at all -- so a Partial cannot
# quietly become a Built -- but "cites a path that exists" is not the
# same as "is held by a test".
#
# What can be checked mechanically is checked here. What cannot is said
# plainly: no test can confirm that a named test actually exercises the
# capability its row describes. That remains a matter of review.

def _evidence_paths():
    return sorted({p for _, row in all_rows() for p in row.evidence})


@pytest.mark.parametrize("rel", _evidence_paths())
def test_a_cited_test_file_actually_defines_tests(rel):
    """A row may cite a test file or an analysis script, and the two have
    different obligations. A file under tests/ must define at least one
    test function; anything else must be real code, not a stub."""
    import ast

    path = REPO / rel
    tree = ast.parse(path.read_text())
    if rel.startswith("tests/"):
        tests = [n.name for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name.startswith("test")]
        assert tests, (
            f"{rel} is cited as evidence but defines no test function, so "
            "it holds nothing")
    else:
        defined = [n for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef))]
        assert defined, f"{rel} is cited as evidence but defines nothing"
        assert ast.get_docstring(tree), (
            f"{rel} is cited as evidence and is not a test, so it must at "
            "least say what it establishes")


def test_every_cited_test_is_collectable_by_pytest():
    """A row cannot cite a file the suite cannot even collect -- a syntax
    error or a bad import would otherwise leave the page claiming
    evidence from a test that never runs."""
    import subprocess
    import sys

    paths = [p for p in _evidence_paths() if p.startswith("tests/")]
    assert paths, "no row cites a test at all"
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q",
         "-p", "no:cacheprovider", *paths],
        cwd=REPO, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, (
        "pytest cannot collect every cited test:\n"
        + (out.stdout or "")[-2000:] + (out.stderr or "")[-2000:])


def test_the_page_says_how_the_audit_can_be_dated():
    """An audit nobody can date cannot be re-checked, and a build date is
    not a date: the image's falls back to today when none is passed. The
    page therefore stamps the COMMIT, which is baked in and verifiable
    against the public repository."""
    page = ROADMAP.read_text()
    assert "COGNISOM_GIT_SHA" in page, (
        "the page does not stamp the commit it was generated from")
    assert "/commit/" in page, "the commit is not linked to the repository"


def test_no_row_retypes_a_version_this_repo_already_knows():
    """A version number in a row's prose is a copy, and copies drift.

    The Bio-USD row read "Version 0.2.0, archived with a DOI." while the
    package was 0.5.0 -- it had been wrong since 0.3.0 shipped, on a PUBLIC
    page, because the number was a literal inside a sentence and nothing
    ever compared it to the package. Same shape as the README's stale
    verdict: a substring check cannot see a stale number sitting beside a
    fresh one, so there has to be a check that knows the real value.

    This asserts the live version is the one quoted, which a derived note
    passes for free and a retyped one fails the next time either moves.
    """
    from cognisom.biousd.standard.vocabulary import (
        ARCHIVED_VERSION, VERSION)

    rows = [r for layer in LAYERS for r in layer.rows if "Bio-USD" in r.name]
    assert rows, "the Bio-USD row has gone; this test needs re-pointing"
    for row in rows:
        assert f"Version {VERSION}" in row.note, (
            f"the roadmap says {row.note!r}; Bio-USD is {VERSION}")
        # And no version string this repo does not KNOW, which is what a
        # half-done edit leaves behind.
        #
        # The known set is two values, not one, and that widening is not
        # a weakening -- it is the fix for what this test could not see.
        # On 2026-12-14 the row read "Version 0.6.0, archived with a DOI."
        # and this assertion passed, because 0.6.0 WAS the current
        # version. The stale thing was the archival claim beside it:
        # 0.6.0 is a draft with no tag and no Zenodo record. A number
        # check cannot catch a false sentence about a fresh number.
        # tests/test_the_pages_do_not_publish_an_unreleased_version.py
        # pins the claim itself; this still pins the number.
        known = {VERSION, ARCHIVED_VERSION}
        stale = re.findall(r"\b0\.\d+\.\d+\b", row.note)
        assert set(stale) <= known, (
            f"the row also quotes {sorted(set(stale) - known)}")
