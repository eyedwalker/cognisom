"""The project grades its numbers against one vocabulary, not six.

Every quantitative module here labels its numbers with where they came
from, and that labelling is load-bearing: the methods page, the cell
catalogue and every external claim about what is sourced rest on it.

Before these tests the vocabulary was declared independently five times
with three mutually incompatible value sets, and the engine -- which
holds most of the numbers -- validated nothing at all. The consequence
was not theoretical: ``calibration-choice`` entered live use on the kill
path while the file using it still documented three statuses, and the
only code that knew the fourth word existed was a translation dict in a
dashboard page.

So these tests are about one property: a status string is either a word
the project has agreed on, in the one place agreement is recorded, or it
fails here.
"""

from __future__ import annotations

import ast
import pathlib
from typing import Dict, List, Set, Tuple

import pytest

from cognisom import provenance as prov
from cognisom.provenance import Provenance, ProvenancedValue

REPO = pathlib.Path(__file__).resolve().parents[1]
PACKAGE = REPO / "cognisom"

#: Classes whose construction carries a provenance status, and the
#: position of the status in their positional signature.
PROVENANCED: Dict[str, int] = {
    "KillParameter": 3,
    "TregParameter": 3,
    "EscapeParameter": 3,
    "DrugPenetration": 1,
    "PathwayParameter": 3,
    "Quantity": 2,
    "Parameter": 2,
}


def _sources() -> List[pathlib.Path]:
    return sorted(PACKAGE.rglob("*.py"))


def _status_literals() -> List[Tuple[pathlib.Path, int, str]]:
    """Every status string literal handed to a provenanced class."""
    found: List[Tuple[pathlib.Path, int, str]] = []
    for path in _sources():
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(
                node.func, "attr", None)
            index = PROVENANCED.get(name)
            if index is None:
                continue
            keyword = {k.arg: k.value for k in node.keywords}.get("status")
            if isinstance(keyword, ast.Constant) and isinstance(
                    keyword.value, str):
                found.append((path, node.lineno, keyword.value))
            elif (len(node.args) > index
                  and isinstance(node.args[index], ast.Constant)
                  and isinstance(node.args[index].value, str)):
                found.append((path, node.lineno, node.args[index].value))
    return found


def test_every_status_written_anywhere_is_a_word_the_project_agreed_on():
    """The guard the engine did not have.

    A status was an unvalidated ``str`` on four frozen dataclasses, so a
    new word cost nothing to introduce and nothing noticed. Now a word
    that is not in ``provenance.ALIASES`` fails here, which forces the
    decision to be made next to the enum rather than beside the number.
    """
    literals = _status_literals()
    assert literals, "found no provenanced constructions; the scan is broken"

    unknown = []
    for path, line, status in literals:
        try:
            prov.coerce(status)
        except ValueError:
            unknown.append(f"{path.relative_to(REPO)}:{line} {status!r}")
    assert not unknown, (
        "status words with no entry in cognisom/provenance.py:\n  "
        + "\n  ".join(unknown)
        + "\nAdd the word to ALIASES (deciding which grade it means) "
          "rather than inventing a sixth vocabulary.")


def test_the_scan_would_catch_a_new_word():
    """A 0-failure scan is worthless if the scan cannot fail."""
    assert prov.coerce("calibration-choice") is Provenance.CALIBRATED, (
        "the word whose silent arrival is the reason these tests exist")
    with pytest.raises(ValueError):
        prov.coerce("calibration choice")      # a plausible near-miss
    with pytest.raises(ValueError):
        prov.coerce("Sourced")                 # case matters
    with pytest.raises(ValueError):
        prov.coerce("")


def test_no_module_declares_its_own_status_vocabulary():
    """Catch a sixth vocabulary at birth.

    Two modules used to hand-write the same five words and claim in a
    comment that they were "shared with" a file they did not import.
    A tuple or dict literal holding three or more vocabulary words,
    anywhere but provenance.py, is that happening again.
    """
    words = set(prov.ALIASES)
    offenders = []
    for path in _sources():
        if path.name == "provenance.py":
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
                literal: Set[str] = {
                    e.value for e in node.elts
                    if isinstance(e, ast.Constant) and isinstance(e.value, str)}
            elif isinstance(node, ast.Dict):
                literal = {
                    k.value for k in node.keys
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)}
            else:
                continue
            overlap = literal & words
            if len(overlap) >= 3:
                offenders.append(
                    f"{path.relative_to(REPO)}:{node.lineno} {sorted(overlap)}")
    assert not offenders, (
        "these look like re-declared provenance vocabularies; derive them "
        "from cognisom.provenance instead:\n  " + "\n  ".join(offenders))


def test_the_engine_classes_share_one_implementation():
    """Three byte-identical copies, including the comment, are now one."""
    from cognisom.engine.py.immune.escape_variation import EscapeParameter
    from cognisom.engine.py.immune.kill_calibration import KillParameter
    from cognisom.engine.py.immune.treg_suppression import TregParameter

    for cls in (KillParameter, TregParameter, EscapeParameter):
        assert issubclass(cls, ProvenancedValue), cls
        assert "as_dict" not in vars(cls), (
            f"{cls.__name__} has its own as_dict again; it is inherited")
        assert "__post_init__" not in vars(cls), (
            f"{cls.__name__} re-implements validation; it is inherited")


def test_an_unvalidated_status_cannot_reach_a_parameter():
    """Every provenanced class rejects a word, an empty source, or both."""
    from cognisom.engine.py.immune.kill_calibration import KillParameter
    from cognisom.engine.py.pharmacology.exposure import DrugPenetration
    from cognisom.genomics.ar_pathway_parameters import PathwayParameter
    from cognisom.modules.signalling import Quantity

    with pytest.raises(ValueError):
        KillParameter(1.0, 0.0, 2.0, "plausible", "a source")
    with pytest.raises(ValueError):
        DrugPenetration(100.0, "plausible", "a source")
    with pytest.raises(ValueError):
        PathwayParameter("k", 1.0, "s^-1", "plausible", "a source")
    with pytest.raises(ValueError):
        Quantity(1.0, "µm", "plausible", "a source")

    # A grade with nothing written beside it is a label, not evidence.
    with pytest.raises(ValueError):
        KillParameter(1.0, 0.0, 2.0, "ESTIMATE", "")
    with pytest.raises(ValueError):
        KillParameter(1.0, 0.0, 2.0, "ESTIMATE", "   ")


def test_a_parameter_cannot_sit_outside_its_own_range():
    from cognisom.engine.py.immune.kill_calibration import KillParameter

    KillParameter(48.0, 48.0, float("inf"), "ESTIMATE", "a one-sided range")
    with pytest.raises(ValueError):
        KillParameter(5.0, 0.0, 2.0, "sourced", "a source")


def test_the_legacy_spellings_mean_what_the_dashboard_said_they_meant():
    """The translation that used to live in a dashboard page.

    ``cell_catalog._kill_status`` held this mapping as a dict literal and
    was the only place it existed. If the collapse were wrong, the cells
    page would silently relabel every engine parameter.
    """
    assert prov.display("sourced") == "measured"
    assert prov.display("derived") == "derived"
    assert prov.display("ESTIMATE") == "estimate"
    assert prov.display("calibration-choice") == "model choice"


def test_every_grade_has_a_label_and_a_meaning():
    for grade in Provenance:
        assert grade in prov.DISPLAY, grade
        assert grade in prov.MEANING, grade
        assert grade in prov.RANK, grade
        assert prov.MEANING[grade].strip().endswith("."), grade
    assert len(set(prov.DISPLAY.values())) == len(Provenance), (
        "two grades share a display label, so the page cannot tell them apart")
    assert len(prov.DISPLAY_ORDER) == len(Provenance)


def test_both_spelling_systems_cover_every_grade_exactly_once():
    """The pages build their badge maps from these, so a gap is a gap on
    the page: a grade with no badge, or two grades sharing one."""
    for name, mapping in (("DISPLAY", prov.DISPLAY), ("ENGINE", prov.ENGINE)):
        assert set(mapping) == set(Provenance), f"{name} misses a grade"
        assert len(set(mapping.values())) == len(Provenance), (
            f"{name} gives two grades the same word")
        for word in mapping.values():
            assert prov.coerce(word) in Provenance, (
                f"{name}[{word!r}] is not itself a recognised spelling")
    assert prov.ENGINE[Provenance.DERIVED] == prov.DISPLAY[Provenance.DERIVED], (
        "'derived' is the one word both systems share; if that changed, "
        "every lookup that does not go through coerce() is now ambiguous")


def test_a_calibrated_value_outranks_an_estimate():
    """The one merge decision that changed an existing ordering.

    The library ranked ``calibrated`` above ``estimated`` and argued for
    it: a calibrated value is constrained by an observable it must name,
    whereas an estimate is a judgement. The cell catalogue listed them
    the other way round, as a side effect of dict insertion order, and
    described the result as "most to least trustworthy". The library's
    ranking is the one that was reasoned about, so it wins, and the cells
    page column order follows it.
    """
    assert prov.at_least("calibration-choice", "ESTIMATE")
    assert not prov.at_least("ESTIMATE", "calibration-choice")
    assert prov.DISPLAY_ORDER.index("model choice") < \
        prov.DISPLAY_ORDER.index("estimate")


def test_the_grade_tiers_are_what_the_project_claims_publicly():
    assert Provenance.PLACEHOLDER not in prov.SIMULATION_GRADE, (
        "a placeholder must never be consumable by a run")
    assert Provenance.ESTIMATED not in prov.PUBLICATION_GRADE, (
        "an estimate is not defensible in a paper")
    assert Provenance.CALIBRATED in prov.PUBLICATION_GRADE, (
        "a calibrated value qualifies because it must name its observable")
    assert prov.PUBLICATION_GRADE < prov.SIMULATION_GRADE


def test_the_library_and_the_engine_use_the_same_enum_object():
    """Not merely equal values -- the same object, so it cannot drift."""
    from cognisom.library.parameters import Provenance as library_enum

    assert library_enum is Provenance


def test_the_canonical_module_stays_an_import_leaf():
    """Several engine modules import nothing from cognisom.

    This module is now imported by the engine, so if it ever grows a
    dependency on the entity library or the dashboard it drags that into
    the engine's import graph. ``library/parameters.py`` is the warning:
    2,000 lines of good provenance design welded to BioEntity.
    """
    tree = ast.parse((PACKAGE / "provenance.py").read_text())
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if (node.module or "").startswith("cognisom") or node.level:
                imported.append(node.module)
        elif isinstance(node, ast.Import):
            imported += [a.name for a in node.names
                         if a.name.startswith("cognisom")]
    assert not imported, f"provenance.py must import no cognisom module: {imported}"
