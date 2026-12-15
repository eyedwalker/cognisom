"""Page 12 may not present a generator's output as a simulation result.

The 3D Visualization page has eight tabs. Four of them show a run. The
other four showed, with no label of any kind:

* "3D Concentration Fields" -- ``generate_demo_fields()``, an analytic
  function of the radius plus seeded noise, offering a VEGF field the
  engine does not carry, under a heading naming a solver's output;
* "Cell Interaction Network" -- ``generate_demo_interactions()``, a
  random source, a random target and a random type, with an
  "Interaction Statistics" panel quoting the mean, max and min of a
  ``uniform(0.1, 1.0)`` to three decimals;
* "Biological Process Simulations" -- 1,250 lines of hand-authored
  Three.js, three of whose five processes (the central dogma, viral
  infection, apoptosis) are modelled by no module at all;
* "Detailed Cell View -- Prim Editor" -- an organelle drawing tool, on
  an engine whose ``CellState`` has no organelle of any kind.

and the page's own "Real Simulation" banner listed a module
(``cell_mechanics``) that its ``modules_enabled`` dict switched off.

These tests read the page's source. That is a weak instrument -- it can
see a string and not what the browser renders -- so each one says what
it cannot see, and ``test_what_these_checks_cannot_see`` says it for
the file.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PAGE = REPO_ROOT / "cognisom" / "dashboard" / "_pages" / "12_3d_visualization.py"


@pytest.fixture(scope="module")
def page() -> str:
    return PAGE.read_text()


@pytest.fixture(scope="module")
def code(page: str) -> str:
    """The page with whole-line comments stripped.

    A substring check cannot otherwise tell a call from the comment that
    records its removal, and every fix in this file left such a comment
    behind on purpose.
    """
    return "\n".join(
        ln for ln in page.splitlines() if not ln.lstrip().startswith("#")
    )


# ── The banner names only modules the page switches on ───────────────

#: Bullet text -> the `modules_enabled` key it claims. A bullet naming a
#: module must be matched by that module being True in the dict.
BANNER_CLAIMS = {
    "Metabolism": "cellular",
    "Cell cycle": "cellular",
    "Immune response": "immune",
    "Blood supply": "vascular",
    "Androgen receptor": "ar_signaling",
}


def _modules_enabled(code: str) -> dict:
    """The literal dict the page builds, as {name: source expression}."""
    body = re.search(r"modules_enabled = \{(.*?)\n        \}", code, re.S)
    assert body, "modules_enabled dict not found -- has it been renamed?"
    out = {}
    for name, value in re.findall(
        r'"(\w+)":\s*([^,\n]+),', body.group(1)
    ):
        out[name] = value.strip()
    return out


def test_every_banner_bullet_names_a_module_the_page_enables(code: str):
    """The claim that broke: "Cell mechanics (repulsion, adhesion,
    chemotaxis)" sat at the top of a banner headed "Real Simulation",
    and no key named cell_mechanics existed in the dict at all -- so the
    engine's own default (off, because its stiffnesses are unsourced)
    applied and the page advertised a module it never ran."""
    enabled = _modules_enabled(code)
    banner = re.search(r'st\.info\("""(.*?)"""\)', code, re.S)
    assert banner, "the Real Simulation banner was not found"
    text = banner.group(1)

    for phrase, module in BANNER_CLAIMS.items():
        if phrase in text:
            assert module in enabled, (
                f"the banner claims {phrase!r} but modules_enabled has no "
                f"{module!r} key -- and registration is .get(name, False), "
                f"so an absent key is OFF, not defaulted"
            )
            assert enabled[module] not in ("False", "None"), (
                f"the banner claims {phrase!r} but {module} is "
                f"{enabled[module]} in modules_enabled"
            )


def test_the_banner_does_not_claim_cell_mechanics(code: str):
    banner = re.search(r'st\.info\("""(.*?)"""\)', code, re.S)
    assert banner
    assert "Cell mechanics" not in banner.group(1), (
        "cell_mechanics is off on this page; the banner must not list it"
    )


def test_every_module_is_named_in_the_dict(code: str):
    """An omission must not be able to be a decision again.

    `modules_enabled` REPLACES EngineRunner's defaults rather than
    updating them, and registration is `.get(name, False)`. ar_signaling
    -- the AR/PSA pathway, the subject of the product -- was absent, and
    so was silently off on the one page advertising "the actual Cognisom
    physics engine".
    """
    enabled = _modules_enabled(code)
    for module in (
        "cellular", "immune", "vascular", "spatial", "lymphatic",
        "molecular", "ar_signaling", "cell_mechanics", "epigenetic",
        "circadian", "morphogen",
    ):
        assert module in enabled, (
            f"{module} is not named in modules_enabled, so it is off by "
            f"omission rather than by decision"
        )


def test_the_ar_pathway_is_on(code: str):
    """Without it castration and enzalutamide have nothing to act on."""
    assert _modules_enabled(code)["ar_signaling"] == "True"


# ── Generated data is labelled, every time it is shown ───────────────

#: Every call on this page that returns invented data. Each must have a
#: provenance warning within this many source lines of it.
GENERATORS = (
    "generate_demo_fields",
    "generate_demo_interactions",
    "generate_demo_cells",
)

#: The phrase a surface must carry. One wording, so it reads the same
#: wherever a user meets it, and so this check cannot be satisfied by a
#: vaguer word like "demo" or "preview" -- both of which were already
#: on the page while it was showing a radial formula as solver output.
LABEL = "not simulation output"

WINDOW = 40


def _line_numbers(code: str, needle: str) -> list:
    return [i for i, ln in enumerate(code.splitlines()) if needle in ln]


@pytest.mark.parametrize("generator", GENERATORS)
def test_each_generator_call_sits_near_a_provenance_label(
    code: str, generator: str
):
    lines = code.splitlines()
    calls = _line_numbers(code, generator + "(")
    assert calls, f"{generator} is no longer called -- update this test"
    for n in calls:
        window = "\n".join(lines[max(0, n - WINDOW): n + WINDOW])
        assert LABEL in window, (
            f"{generator} is called at line {n + 1} with no "
            f"{LABEL!r} label within {WINDOW} lines. A viewer cannot "
            f"tell a generated surface from a run."
        )


def test_the_fields_tab_prefers_a_run(code: str):
    """get_field_grids before generate_demo_fields, not instead of it."""
    assert "get_field_grids()" in code, (
        "the fields tab must ask the runner for real grids"
    )
    grids = code.index("get_field_grids()")
    demo = code.index("generate_demo_fields(")
    assert grids < demo, (
        "the demo fields are generated before the run is consulted"
    )


def test_the_network_tab_prefers_a_run(code: str):
    assert "get_kill_interactions()" in code
    assert code.index("get_kill_interactions()") < code.index(
        "generate_demo_interactions("
    )


def test_the_three_js_blocks_are_not_called_simulations(page: str):
    """"Biological Process Simulations", over hand-authored animation.

    Three of its five processes are modelled by no module in this
    repository. Calling them simulations on a page whose other tabs show
    real runs is the whole defect.
    """
    assert "Biological Process Simulations" not in page
    assert "Biological Process Animations" in page


def test_every_three_js_block_carries_a_label(page: str):
    """The three in-browser viewers that show no engine data."""
    for heading in (
        "Demo Visualization (No Engine)",
        "Detailed Cell View — Prim Editor",
        "Biological Process Animations",
    ):
        assert heading in page, f"{heading!r} is gone -- update this test"
        after = page[page.index(heading): page.index(heading) + 1200]
        assert LABEL in after, (
            f"{heading!r} shows no engine data and carries no "
            f"{LABEL!r} label"
        )


def test_the_export_tab_states_each_datasets_provenance(code: str):
    """A .pdb or .gltf carries no record of what made it.

    The exporters write cells, fields and interactions from three
    session keys filled by three different tabs, each of which may hold
    a run or a generator. The file leaves the page with nothing in it to
    say which, so the one place that can say it is this tab.
    """
    tab = code[code.index("with tab_export:"):]
    for key in (
        "viz_cells_source", "viz_fields_source", "viz_interactions_source",
    ):
        assert key in tab, (
            f"the export tab does not read {key}, so it cannot say "
            f"whether what it is writing came from a run"
        )


@pytest.mark.parametrize("key,writer", [
    ("viz_cells_source", "tab_cells"),
    ("viz_fields_source", "tab_fields"),
    ("viz_interactions_source", "tab_network"),
])
def test_each_provenance_key_is_written_where_its_data_is_made(
    code: str, key: str, writer: str
):
    """A key the export tab reads and nothing writes reads as absent,
    and absent is the one value that must never be taken for a run."""
    start = code.index(f"with {writer}:")
    end = len(code)
    for other in ("tab_live3d", "tab_cells", "tab_fields", "tab_network",
                  "tab_inspect", "tab_lineage", "tab_omniverse", "tab_export"):
        marker = f"with {other}:"
        at = code.find(marker, start + 1)
        if at != -1:
            end = min(end, at)
    assert f'"{key}"' in code[start:end], (
        f"{key} is not set inside {writer}, the tab that makes that data"
    )


def test_what_these_checks_cannot_see():
    """Named so a reader does not mistake this file for proof.

    These are substring assertions over a Streamlit script. They cannot
    see whether a label actually renders, whether it renders ABOVE the
    figure it describes rather than below the fold, whether a user reads
    it, or whether the figure a label sits near is the figure it is
    about. They cannot execute a tab: Streamlit's script model means the
    only honest check of that is loading the page. And they cannot tell
    whether the data a run supplies is CORRECT -- only that a run was
    asked before a generator was.
    """
    assert True
