"""The public figure's numbers come from its run, not from the page.

``/?page=biousd`` shows a committed PNG of a Bio-USD stage carrying
``bio:cell:peptide`` and ``bio:cell:peptideOccupancy``. A picture cannot
be regenerated on a page load -- it needs the real MHCflurry predictor
and a couple of minutes of engine time -- so it is drawn once by
``scripts/render_target_figures.py`` and committed with a manifest
recording the run that produced it.

That arrangement has one failure mode, and it is the whole reason for
this file: a caption typed under a committed picture goes stale the
first time the picture is redrawn, and nothing anywhere fails when it
does. So the page is forbidden from typing the run's numbers. It must
read them out of the manifest, and the manifest must agree with the
script's own constants -- otherwise the manifest is a record of some
other run.

What is NOT checked here: that the pixels show what the caption says.
Nothing mechanical can check that. What is checked is that every number
a visitor reads traces to a file written by the run.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
ASSETS = REPO / "cognisom" / "dashboard" / "assets"
MANIFEST = ASSETS / "target_figures.json"
FIGURE = ASSETS / "what_a_t_cell_sees.png"
CANDIDATES = ASSETS / "candidate_targets.png"
PAGE = REPO / "cognisom" / "dashboard" / "_pages" / "45_biousd.py"
SCRIPT = REPO / "scripts" / "render_target_figures.py"


@pytest.fixture(scope="module")
def manifest():
    assert MANIFEST.is_file(), (
        f"{MANIFEST.name} is missing. The page reads its caption from this "
        "file; without it the caption silently drops every number.")
    return json.loads(MANIFEST.read_text())


# ── the assets are there and are what they claim ─────────────────────

def test_both_figures_are_committed_and_are_real_pngs():
    for path in (FIGURE, CANDIDATES):
        assert path.is_file(), f"{path.name} is not committed"
        # Git LFS pointers and truncated downloads both pass is_file().
        head = path.read_bytes()[:8]
        assert head == b"\x89PNG\r\n\x1a\n", (
            f"{path.name} is not a PNG ({head!r}); a pointer file or a "
            "truncated write would render as a broken image")
        assert path.stat().st_size > 20_000, (
            f"{path.name} is {path.stat().st_size} bytes -- too small to be "
            "the rendered figure")


def test_the_assets_directory_is_not_gitignored_for_pngs():
    # cognisom/.gitignore excludes assets but re-includes *.png there.
    # If that negation is ever dropped, the figures vanish from a clone
    # and the page falls back to showing nothing, silently.
    ignore = (REPO / "cognisom" / ".gitignore").read_text()
    assert "!dashboard/assets/*.png" in ignore, (
        "the re-include for dashboard PNGs is gone; the committed figures "
        "will not reach a fresh clone")


# ── the manifest records the run the script performs ─────────────────

def test_the_manifest_agrees_with_the_scripts_own_constants(manifest):
    source = SCRIPT.read_text()

    def constant(name):
        match = re.search(rf"^{name} = (.+?)(?:\s+#.*)?$", source, re.M)
        assert match, f"{name} is no longer a module constant in {SCRIPT.name}"
        return eval(match.group(1))  # noqa: S307 -- a literal we just matched

    assert manifest["seed"] == constant("SEED"), (
        "the manifest was written by a run at a different seed, so the "
        "committed figure is not the one this script reproduces")
    assert manifest["hours"] == constant("HOURS")
    label, fraction = manifest["subclonal"]
    assert label == constant("SUBCLONAL_LABEL")
    assert fraction == constant("SUBCLONAL_FRACTION")


def test_the_two_panels_make_the_contrast_the_caption_describes(manifest):
    stages = {s["tag"]: s for s in manifest["stages"]}
    assert set(stages) == {"strong", "weak"}, sorted(stages)
    strong, weak = stages["strong"], stages["weak"]
    cancer = manifest["cancer"]

    # The point of the figure is that occupancy and reach are different
    # axes. If the tight binder reached every cell, or the two binders
    # had the same affinity, the picture would show one thing twice.
    assert strong["ic50_nm"] < weak["ic50_nm"], (
        "the panel labelled the tight binder does not bind more tightly")
    assert 0 < strong["carriers"] < cancer, (
        f"the subclonal target reaches {strong['carriers']} of {cancer} "
        "cancer cells; the figure's left panel only says something if it "
        "is some of them")
    assert weak["carriers"] == cancer, (
        "the clonal target is supposed to reach every cancer cell")
    assert strong["peptide"] != weak["peptide"]


def test_the_subclonal_panel_is_near_the_fraction_that_was_asked_for(
        manifest):
    # Pinned as a PROPERTY with the number beside it, not as an equality:
    # the carrier count is an engine outcome at one seed, and
    # _founder_carries spreads carriers deterministically rather than
    # hitting the fraction exactly. 26/82 = 0.317 against a requested
    # 0.30. A wide band still fails if the fraction stops being honoured.
    _, fraction = manifest["subclonal"]
    strong = next(s for s in manifest["stages"] if s["tag"] == "strong")
    share = strong["carriers"] / manifest["cancer"]
    assert abs(share - fraction) < 0.10, (
        f"{strong['carriers']} of {manifest['cancer']} cancer cells is "
        f"{share:.3f}, nowhere near the requested {fraction}")


def test_the_candidate_rows_are_a_superset_of_the_two_panels(manifest):
    peptides = {row["peptide"] for row in manifest["rows"]}
    assert len(manifest["rows"]) > 2, "only the panels were recorded"
    for stage in manifest["stages"]:
        assert stage["peptide"] in peptides, (
            f"{stage['peptide']} is drawn as a panel but is not among the "
            "candidates the run scored")


# ── a public page may not find its files through __file__ ────────────
#
# This section exists because the lane below was GREEN while production
# rendered nothing at all.
#
# app.py serves a public page with ``exec(compile(page.read_text(), ...))``,
# which does not rebind ``__file__``. Inside an exec'd page ``__file__``
# is still app.py's, so ``Path(__file__).parent.parent / "assets"``
# resolved to ``cognisom/assets`` -- a directory that does not exist.
# ``_TARGETS_PNG.exists()`` was False and the whole section was skipped,
# silently, on the only route real visitors take.
#
# AppTest.from_file runs the page as a script, where ``__file__`` IS the
# page, so every render test passed. The rule below is checked
# statically against the source, because that is the thing the two
# execution paths disagree about.

def _public_page_files():
    """The pages app.py serves by exec, read out of its own table."""
    app = (REPO / "cognisom" / "dashboard" / "app.py").read_text()
    names = re.findall(r'"\w+": \("(\d+_\w+\.py)"', app)
    assert names, "could not read _PUBLIC_PAGES out of app.py"
    return [REPO / "cognisom" / "dashboard" / "_pages" / n for n in names]


#: The BARE builtin only. ``some_module.__file__`` is the correct
#: pattern and must not be flagged -- it is an attribute of an imported
#: module, which is exactly what survives exec.
_BARE_DUNDER_FILE = re.compile(r"(?<![\w.])__file__")


@pytest.mark.parametrize("page", _public_page_files(),
                         ids=lambda p: p.name)
def test_a_public_page_does_not_locate_files_through_dunder_file(page):
    uses = [line.strip() for line in page.read_text().splitlines()
            if _BARE_DUNDER_FILE.search(line)
            and not line.strip().startswith("#")]
    assert not uses, (
        f"{page.name} is served by exec(), where __file__ is app.py's, so "
        f"these resolve to the wrong directory and fail silently: {uses}. "
        "Resolve from the package instead, as 44_roadmap.py does: "
        'Path(_dashboard_pkg.__file__).resolve().parent / "assets"')


def test_the_guard_above_catches_the_bare_builtin_it_is_about():
    """The regex has to reject one spelling and accept the other, and
    both halves matter: a guard that flags nothing would have passed
    just as quietly as the bug it is here to catch."""
    assert _BARE_DUNDER_FILE.search('Path(__file__).parent / "assets"')
    assert not _BARE_DUNDER_FILE.search(
        'Path(_dashboard_pkg.__file__).resolve().parent / "assets"')
    assert not _BARE_DUNDER_FILE.search(
        'Path(biousd.__file__).resolve().parent / "examples"')


def test_the_figure_section_resolves_its_assets_from_the_package():
    import cognisom.dashboard as dashboard_pkg
    resolved = Path(dashboard_pkg.__file__).resolve().parent / "assets"
    assert resolved == ASSETS, (
        f"this test's idea of the assets directory ({ASSETS}) and the "
        f"page's ({resolved}) have diverged")
    assert (resolved / "what_a_t_cell_sees.png").is_file()


# ── the page may not type what the manifest holds ────────────────────

def test_the_page_does_not_type_the_runs_numbers(manifest):
    source = PAGE.read_text()
    stages = {s["tag"]: s for s in manifest["stages"]}
    typed = [value for value in (
        str(manifest["cells"]), f"{manifest['cells']:,}",
        str(manifest["seed"]),
        str(stages["strong"]["carriers"]),
        stages["strong"]["peptide"], stages["weak"]["peptide"],
        f"{stages['strong']['ic50_nm']:.1f}",
        f"{stages['weak']['ic50_nm']:.1f}",
    ) if value in source]
    assert not typed, (
        f"the page types values that belong to the run: {typed}. They must "
        "be read from target_figures.json, or they go stale the next time "
        "the figure is redrawn and nothing fails.")


def _caption_helper():
    """The page's ``_targets_caption``, lifted out of a module that runs.

    A Streamlit page executes on import, so the helper is compiled from
    the page's AST instead. That keeps this check cheap enough to be an
    ordinary test rather than a page render.
    """
    import ast
    tree = ast.parse(PAGE.read_text())
    found = [node for node in tree.body
             if isinstance(node, ast.FunctionDef)
             and node.name == "_targets_caption"]
    assert found, (
        "the page no longer has a _targets_caption helper; if the caption "
        "moved, move this check with it rather than deleting it")
    namespace = {"json": json, "Path": Path}
    exec(compile(ast.Module(body=found, type_ignores=[]),  # noqa: S102
                 str(PAGE), "exec"), namespace)
    return namespace["_targets_caption"]


def test_the_caption_quotes_the_manifest_it_is_given(manifest, tmp_path):
    caption = _caption_helper()
    other = dict(manifest, cells=7, cancer=3, seed=1,
                 stages=[dict(manifest["stages"][0], carriers=1),
                         dict(manifest["stages"][1], carriers=3)])
    path = tmp_path / "other_run.json"
    path.write_text(json.dumps(other))
    text = caption(path)
    assert "7 cells" in text and "3 of them cancer" in text, text
    assert "seed 1" in text, text
    assert str(manifest["cells"]) not in text, (
        "the caption reported the committed run's cell count for a "
        "different manifest, so it is not reading the file")


def test_a_missing_manifest_drops_the_numbers_and_keeps_the_caveats(tmp_path):
    # The failure a visitor must never see is a confident number for a
    # run that did not happen. Losing the numbers is the right failure.
    caption = _caption_helper()
    text = caption(tmp_path / "absent.json")
    assert "Research use only" in text
    assert not re.search(r"\d", text.replace("MHCflurry", "")), (
        f"a caption with no manifest still printed a number: {text!r}")


def test_a_corrupt_manifest_does_not_break_the_page(tmp_path):
    caption = _caption_helper()
    for body in ("{not json", "{}", '{"stages": []}', "[]"):
        path = tmp_path / "bad.json"
        path.write_text(body)
        text = caption(path)
        assert "Research use only" in text, body


# ── rendered, not just parsed ────────────────────────────────────────

def _render():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PAGE), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_the_page_shows_the_figure_with_the_manifests_numbers(manifest):
    at = _render()
    assert at.get("imageContainer") or at.get("image"), (
        "the Bio-USD page renders no image; the figure section did not run")

    captions = "\n".join(c.value for c in at.caption)
    stages = {s["tag"]: s for s in manifest["stages"]}
    for expected in (f"{manifest['cells']:,}", str(manifest["cancer"]),
                     str(manifest["seed"]),
                     str(stages["strong"]["carriers"]),
                     stages["strong"]["peptide"], stages["weak"]["peptide"]):
        assert expected in captions, (
            f"{expected!r} is in the manifest but not in any caption the "
            "page rendered")
    assert "Research use only" in captions


def test_the_figure_section_names_both_columns_it_is_about():
    at = _render()
    text = "\n".join(m.value for m in at.markdown)
    for primvar in ("bio:cell:peptide", "bio:cell:peptideOccupancy",
                    "bio:cell:mhc1"):
        assert primvar in text, (
            f"the figure section does not name {primvar}; a reader cannot "
            "tell which columns the picture is of")
