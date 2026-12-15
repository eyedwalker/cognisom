"""An event the engine records is drawn, or the writer says it is not.

``DEFAULT_STYLES`` carried five of the nine kinds the recorder maps.
``exhaustion``, ``hypoxia``, ``metastasis`` and ``recruitment`` were
recorded on every run and dropped by every writer, into an ``unstyled``
counter nothing printed. A T cell going exhausted, a cancer cell leaving
by a lymphatic and an immune cell being recruited are three of the
mechanisms this product exists to show.

Two of the four also carried no coordinate, because their emitters left
``position`` out of the payload and the recorder never resolves one
after the fact -- so adding a style alone would have drawn nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cognisom.visualization.interaction_recorder import DEFAULT_EVENT_KINDS
from cognisom.visualization.interaction_usd import (
    DEFAULT_STYLES, STYLELESS_BY_DESIGN,
)


def test_every_recorded_kind_is_styled_or_declared_styleless():
    """The property, not the count.

    A kind added to the recorder's map and to neither table here is
    silently dropped by every writer, which is exactly how four of them
    went unnoticed for a month.
    """
    recorded = set(DEFAULT_EVENT_KINDS.values())
    accounted = set(DEFAULT_STYLES) | set(STYLELESS_BY_DESIGN)
    missing = recorded - accounted
    assert not missing, (
        f"these kinds are recorded and neither drawn nor declared "
        f"undrawable: {sorted(missing)}"
    )


def test_the_four_that_were_dropped_are_accounted_for():
    """Pinned beside the property above, as the instance that found it."""
    assert "exhaustion" in DEFAULT_STYLES
    assert "metastasis" in DEFAULT_STYLES
    assert "recruitment" in DEFAULT_STYLES
    assert "hypoxia" in STYLELESS_BY_DESIGN


def test_hypoxia_is_declared_undrawable_with_a_reason():
    """It is a per-step census, not a located event.

    ``vascular_module`` emits it with a count and no coordinate, and the
    hypoxic cells themselves are already drawn, as halos, by
    ``author_cell_oxygen``. Giving it a marker would mean inventing a
    position for a number.
    """
    reason = STYLELESS_BY_DESIGN["hypoxia"]
    assert reason and len(reason) > 40, (
        "a kind declared undrawable must say why, or the declaration is "
        "indistinguishable from an oversight"
    )


def test_nothing_is_both_styled_and_declared_styleless():
    overlap = set(DEFAULT_STYLES) & set(STYLELESS_BY_DESIGN)
    assert not overlap, f"contradictory entries: {sorted(overlap)}"


@pytest.mark.parametrize("kind", ["exhaustion", "metastasis", "recruitment"])
def test_each_new_style_is_distinguishable(kind: str):
    """A marker nobody can tell from another marker is not a marker."""
    style = DEFAULT_STYLES[kind]
    assert style.label, f"{kind} has no label"
    others = {
        k: s for k, s in DEFAULT_STYLES.items() if k != kind
    }
    assert style.label not in {s.label for s in others.values()}
    assert (style.shape, style.color) not in {
        (s.shape, s.color) for s in others.values()
    }, f"{kind} is drawn identically to another kind"


# ── The emitters that had to supply a coordinate ─────────────────────
#
# Every emit site for a kind that is DRAWN must put a position in the
# payload. The recorder reads `payload.get("position")` and resolves
# nothing afterwards -- deliberately, because a cell's current position
# is the wrong answer for something that happened forty frames ago -- so
# an emitter that leaves it out produces an event with provenance
# "none" that no style can ever place.
#
# Anchored on the emit CALL, not the first mention of the event name. A
# docstring at the top of a module names every event it emits, and an
# earlier version of this test read that instead and passed on both
# modules while one of them had no position at all.

EMITTERS = [
    ("cognisom/modules/immune_module.py", "EventTypes.TCELL_EXHAUSTED"),
    ("cognisom/modules/immune_module.py", "EventTypes.IMMUNE_RECRUITED"),
    ("cognisom/modules/lymphatic_module.py", "EventTypes.IMMUNE_RECRUITED"),
]


def _emit_payloads(path: str, event: str) -> list:
    """Each `emit_event(<event>, {...})` payload literal in the file."""
    source = (REPO_ROOT / path).read_text()
    needle = "emit_event("
    out = []
    at = 0
    while True:
        call = source.find(needle, at)
        if call == -1:
            break
        at = call + 1
        head = source[call: call + 120]
        if event not in head:
            continue
        brace = source.find("{", call)
        if brace == -1:
            continue
        depth, i = 0, brace
        while i < len(source):
            if source[i] == "{":
                depth += 1
            elif source[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out.append(source[brace: i + 1])
    return out


@pytest.mark.parametrize("path,event", EMITTERS)
def test_every_emitter_of_a_drawn_kind_supplies_a_position(
    path: str, event: str
):
    payloads = _emit_payloads(path, event)
    assert payloads, (
        f"no emit_event({event}, ...) call found in {path} -- has it "
        f"moved? This test cannot guard what it cannot find."
    )
    for payload in payloads:
        assert "'position'" in payload or '"position"' in payload, (
            f"an emit_event({event}, ...) payload in {path} has no "
            f"position, so its marker can never be placed:\n{payload}"
        )


def test_the_payload_finder_is_not_vacuous():
    """It must find exactly the sites grep finds, or the parametrised
    test above passes by locating nothing."""
    assert len(_emit_payloads(
        "cognisom/modules/immune_module.py", "EventTypes.TCELL_EXHAUSTED"
    )) == 1
    assert len(_emit_payloads(
        "cognisom/modules/lymphatic_module.py", "EventTypes.IMMUNE_RECRUITED"
    )) == 1
    # A payload it should NOT match, to show the event filter works.
    assert _emit_payloads(
        "cognisom/modules/lymphatic_module.py", "EventTypes.NO_SUCH_EVENT"
    ) == []
