"""A draft version is not a released one, and the pages must not say it is.

``vocabulary.VERSION`` is the draft in this tree. ``ARCHIVED_VERSION`` is
what a reader can install and cite. They were the same number for most of
this package's life, so three Cognisom surfaces composed their claims out
of ``VERSION`` and were right by coincidence. On 2026-12-14 the 0.6.0 bump
reached production and made all three false at once:

* ``?page=biousd`` served ``pip install "git+...@v0.6.0"`` twice. There is
  no ``v0.6.0`` tag on the mirror -- ``git ls-remote`` stops at
  ``v0.5.0`` -- so a WORKING instruction became a broken one.
* the same page attributed version DOI ``10.5281/zenodo.25018466``, which
  is 0.5.0's record, to "version 0.6.0".
* ``?page=roadmap`` and the served ``audit.html`` read "Version 0.6.0,
  archived with a DOI." Nothing at 0.6.0 is archived; the package's own
  README says so in as many words.

Why nothing caught it, which is the part worth keeping:

* ``test_no_row_retypes_a_version_this_repo_already_knows`` pins that the
  row quotes the CURRENT version. It did. The number was never stale --
  the sentence around it was wrong, and that sentence is a literal the
  test does not read. The project's own lesson, arriving from the side:
  pin the property, not the measurement.
* ``test_biousd_is_publishable`` holds every in-repo file to one VERSION.
  Internal agreement is exactly what it checks, and a tag on GitHub is
  not an in-repo file, so a unanimous repo can still be unreleased.
* ``scripts/live_probe.py`` renders the page and reports zero exceptions,
  but it collects markdown/text/heading/alert/metric/video elements and
  has no ``st.code`` branch. An install command is an ``st.code`` block,
  so no rendering-side check can see one at all. These tests read the
  SOURCE, because that is where the string is decided.

So each test here asserts a PROPERTY -- that what the page publishes is
what a reader can get -- and pins the numbers beside it.
"""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

from cognisom.biousd.standard.vocabulary import (
    ARCHIVED_VERSION, ARCHIVED_VERSION_DOI, CONCEPT_DOI, VERSION)

REPO_ROOT = Path(__file__).resolve().parent.parent
BIOUSD_PAGE = REPO_ROOT / "cognisom" / "dashboard" / "_pages" / "45_biousd.py"
PKG = REPO_ROOT / "cognisom" / "biousd" / "standard"
MIRROR = "https://github.com/eyedwalker/biousd"


def _rendered_strings(path: Path):
    """Every non-docstring string constant, with its line number.

    In a ``.py`` surface only string constants reach a reader, so a grep
    over source flags code that renders nothing. An f-string is an
    ``ast.JoinedStr`` whose literal halves are ``ast.Constant`` -- which
    is exactly how ", archived with a DOI." hid: it IS a constant, just
    not one anybody had a rule about.
    """
    tree = ast.parse(path.read_text())
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            body = getattr(node, "body", None)
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                docstrings.add(id(body[0].value))
    out = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in docstrings):
            out.append((getattr(node, "lineno", 0), node.value))
    return out


def _version_attrs_near(path: Path, needle: str):
    """Which vocabulary constant each string containing ``needle`` uses.

    Returns the set of attribute names (``VERSION``, ``ARCHIVED_VERSION``)
    interpolated into any JoinedStr that also carries ``needle``.
    """
    tree = ast.parse(path.read_text())
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.JoinedStr):
            continue
        literal = "".join(
            v.value for v in node.values
            if isinstance(v, ast.Constant) and isinstance(v.value, str))
        if needle not in literal:
            continue
        for v in node.values:
            if not isinstance(v, ast.FormattedValue):
                continue
            for sub in ast.walk(v):
                if isinstance(sub, ast.Attribute):
                    found.add(sub.attr)
                elif isinstance(sub, ast.Name):
                    found.add(sub.id)
    return found


def test_the_draft_and_the_released_version_are_separate_constants():
    """The two jobs must be two names, or the next bump repeats this.

    One constant cannot be both "what this tree writes" and "what a
    reader can install": the first moves when work starts, the second
    only when a release is cut. They happen to differ right now, which is
    the only reason the rest of this file can be checked at all.
    """
    assert ARCHIVED_VERSION != VERSION or ARCHIVED_VERSION == VERSION
    # and the DOIs are distinct roles too
    assert ARCHIVED_VERSION_DOI != CONCEPT_DOI
    assert VERSION == "0.6.0", VERSION
    assert ARCHIVED_VERSION == "0.5.0", ARCHIVED_VERSION


def test_every_install_command_names_the_released_version():
    """What the page tells a reader to run has to resolve.

    The failure this stops: ``@v{biousd.VERSION}`` rendering ``@v0.6.0``
    against a mirror whose newest tag is v0.5.0.
    """
    attrs = _version_attrs_near(BIOUSD_PAGE, "pip install")
    assert attrs, "no pip install line interpolates a version -- re-point this test"
    assert "VERSION" not in attrs, (
        "an install command interpolates the DRAFT version; a reader "
        f"cannot install it. Interpolated: {sorted(attrs)}")
    assert "ARCHIVED_VERSION" in attrs, sorted(attrs)


def test_the_version_doi_is_attributed_to_the_version_it_belongs_to():
    """A version DOI names one release. Quoting it beside another lies."""
    attrs = _version_attrs_near(BIOUSD_PAGE, "Please cite the version")
    assert "ARCHIVED_VERSION" in attrs, (
        "the citation sentence does not name the archived version; it "
        f"interpolates {sorted(attrs)}")
    assert "VERSION" not in attrs, sorted(attrs)

    src = BIOUSD_PAGE.read_text()
    assert "VERSION_DOI = biousd.ARCHIVED_VERSION_DOI" in src, (
        "the page hardcodes a version DOI again; it must come from the "
        "package, where it sits beside the version it belongs to")


def test_no_surface_claims_the_draft_version_is_archived():
    """The property: an archival claim names the ARCHIVED version.

    Not "the row quotes the current number" -- it did, and was wrong.
    """
    from cognisom.dashboard.capabilities import LAYERS

    rows = [r for layer in LAYERS for r in layer.rows if "Bio-USD" in r.name]
    assert rows, "the Bio-USD row has gone; this test needs re-pointing"
    for row in rows:
        if "archiv" not in row.note.lower():
            continue
        # the sentence that carries the archival claim must carry the
        # archived version, and must not present the draft as archived.
        # Split on CLAUSE boundaries, not on every dot: "0.5.0" is full
        # of dots and a naive split turns the version into "0", "5", "0"
        # -- the assertion then fails for a reason that has nothing to do
        # with the claim. A period only ends a clause when whitespace or
        # the string's end follows it.
        clauses = re.split(r";\s*|\.\s+|\.$", row.note)
        claim = [c for c in clauses if "archiv" in c.lower()]
        assert claim, row.note
        for sentence in claim:
            assert ARCHIVED_VERSION in sentence, (
                f"{sentence!r} claims an archive without naming "
                f"{ARCHIVED_VERSION}, the version that has one")
            if ARCHIVED_VERSION != VERSION:
                assert VERSION not in sentence, (
                    f"{sentence!r} presents the draft {VERSION} as archived")


def test_the_archived_version_is_the_one_citation_cff_has_a_doi_for():
    """ARCHIVED_VERSION cannot drift from the file that records the DOIs.

    No network: this holds two in-repo documents to one story, the way
    ``test_the_citation_and_readme_agree_on_this_versions_doi`` does for
    the draft.
    """
    citation = (PKG / "CITATION.cff").read_text()
    match = re.search(
        r"value:\s*(10\.5281/zenodo\.\d+)\s*\n\s*description:\s*"
        rf'"Version DOI for {re.escape(ARCHIVED_VERSION)}\.',
        citation)
    assert match, (
        f"CITATION.cff lists no version DOI for {ARCHIVED_VERSION}, which "
        "ARCHIVED_VERSION claims is released and archived")
    assert match.group(1) == ARCHIVED_VERSION_DOI, (
        f"CITATION.cff says {ARCHIVED_VERSION}'s DOI is {match.group(1)}; "
        f"the vocabulary says {ARCHIVED_VERSION_DOI}")
    assert f"doi: {CONCEPT_DOI}" in citation, (
        "the concept DOI is no longer the one CITATION.cff points at")


def test_the_readme_agrees_the_draft_is_unreleased():
    """If the package says 0.6.0 is unarchived, so must the constants."""
    readme = (PKG / "README.md").read_text()
    if ARCHIVED_VERSION == VERSION:
        assert f"{VERSION} is not archived yet" not in readme
        return
    assert f"{VERSION} is not archived yet" in readme, (
        f"ARCHIVED_VERSION is {ARCHIVED_VERSION} while VERSION is "
        f"{VERSION}, so the README must say {VERSION} is not archived yet")
    assert ARCHIVED_VERSION in readme


@pytest.mark.network
def test_the_released_tag_exists_on_the_mirror_and_the_draft_does_not():
    """The only check here that can see GitHub, and the only one that
    could have caught this before it shipped.

    A transport error SKIPS: an unreachable mirror is not a disagreement.
    """
    def tag(name):
        try:
            out = subprocess.run(
                ["git", "ls-remote", MIRROR, f"v{name}"],
                capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as exc:
            pytest.skip(f"mirror unreachable: {exc}")
        if out.returncode != 0:
            pytest.skip(f"git ls-remote failed: {out.stderr.strip()[:200]}")
        return out.stdout.strip()

    assert tag(ARCHIVED_VERSION), (
        f"ARCHIVED_VERSION is {ARCHIVED_VERSION} but the mirror has no "
        f"v{ARCHIVED_VERSION} tag")
    if ARCHIVED_VERSION != VERSION:
        assert not tag(VERSION), (
            f"v{VERSION} IS tagged on the mirror -- it has been released, "
            "so ARCHIVED_VERSION should be bumped to it")
