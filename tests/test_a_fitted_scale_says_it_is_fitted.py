"""The continuous cell views must not draw absent data as good data.

``mhc1`` was fixed in #23: a fixed [0, 1] domain, and NaN rather than 1.0
for a cell whose presentation was never modelled. The other three
continuous views carried the same two defects and were left, deliberately,
because each needed its own range decision. This is that decision, and for
all three the answer is the same: **no fixed domain can be chosen from what
the renderer is handed.**

* oxygen -- the engine has more than one unit convention. The Krogh path
  writes a fraction of atmosphere clamped to the run's ``arterial_O2``
  (default 0.21); the field path writes the oxygen field's units, whose own
  code documents a minimum of "14.06 mmHg". ``cell["oxygen"]`` carries no
  unit tag, so a (0, 0.21) domain would saturate every mmHg run solid at
  the top -- a worse misreading than a fitted scale, not a better one.
* glucose -- one unit (mM), but the ceiling is a run parameter: delivery
  drives each cell asymptotically toward ``arterial_glucose`` (default 5.0,
  blood). Pinning 5.0 clips any run configured above it.
* atp -- there is no absolute scale to pin. ``_update_metabolism``
  accumulates it (+100/h aerobic, +50/h glycolytic), floors it at zero and
  never caps it, in no stated unit.

So the fitted scale stays and the COLOURBAR SAYS SO, which is the part that
was actually misleading: a fitted scale that calls itself "O2" invites the
reading that the same colour means the same oxygen in the next frame.

What was unambiguously wrong, and is fixed here, is the DEFAULT. A cell the
engine never gave a value was drawn at the most flattering reading
available -- oxygen 0.21 (arterial), glucose 5.0 (blood), ATP 1000 (the
seeded pool) -- and the hover printed "O2: 0.000" for missing data, which
is anoxia, the reading that kills a cell.
"""

from __future__ import annotations

import json

import pytest

from cognisom.visualization.cell_renderer import CellPopulationRenderer

#: The three views this file is about, with the flattering default each
#: used to apply and the key it reads.
FITTED = {
    "oxygen": 0.21,      # arterial
    "glucose": 5.0,      # blood
    "atp": 1000,         # the seeded pool
}


def _cells(values, key):
    """Two cells: one carrying ``key``, one with the key absent entirely."""
    return [
        {"position": (0.0, 0.0, 0.0), "cell_type": "cancer", "phase": "G1",
         "alive": True, key: values[0]},
        {"position": (10.0, 0.0, 0.0), "cell_type": "normal", "phase": "G1",
         "alive": True},
    ]


def _served(cells, color_by):
    """The marker colours as they reach the browser, through JSON."""
    fig = CellPopulationRenderer().render(cells, color_by=color_by)
    return json.loads(fig.to_json())["data"][0]["marker"]["color"]


# ── an absent value is absent ────────────────────────────────────────


@pytest.mark.parametrize("color_by,flattering", sorted(FITTED.items()))
def test_a_cell_with_no_value_is_not_drawn_as_well_supplied(color_by, flattering):
    served = _served(_cells([flattering / 4.0], color_by), color_by)
    assert served[1] is None, (
        f"{color_by}: the cell with no {color_by} reached the browser as "
        f"{served[1]!r}; it must be null so Plotly leaves it off the scale")
    assert flattering not in [v for v in served if v is not None], (
        f"{color_by}: {flattering} is still being substituted for missing data")


@pytest.mark.parametrize("color_by", sorted(FITTED))
def test_a_recorded_value_still_reaches_the_browser(color_by):
    """The NaN path must not swallow real data."""
    served = _served(_cells([0.5], color_by), color_by)
    assert served[0] == pytest.approx(0.5)


# ── the hover separates "not modelled" from a low reading ────────────


LABEL = {"oxygen": "O2", "glucose": "Glucose", "atp": "ATP"}


def _line(cell, label):
    """The one hover line for ``label``.

    Per-line and not a substring search over the whole hover: an earlier
    version asserted ``"not modelled" in hover``, which its SIBLING lines
    satisfied -- so restoring oxygen's old formatting left the test green
    while the oxygen line read "O2: 0.000" for missing data.
    """
    text = CellPopulationRenderer._hover_text(cell)
    lines = [l for l in text.split("<br>") if l.startswith(label + ":")]
    assert len(lines) == 1, (f"expected one {label} line, got {lines!r}", text)
    return lines[0]


@pytest.mark.parametrize("color_by", sorted(FITTED))
def test_the_hover_distinguishes_unmodelled_from_zero(color_by):
    label = LABEL[color_by]

    absent = _line({"cell_type": "cancer"}, label)
    assert "not modelled" in absent, (
        f"a cell with no {color_by} hovers as {absent!r}")

    zero = _line({"cell_type": "cancer", color_by: 0.0}, label)
    assert "not modelled" not in zero, (
        f"a measured {color_by} of 0.0 reads as missing data")
    assert "0" in zero


def test_a_nan_that_arrives_does_not_print_as_nan():
    text = CellPopulationRenderer._hover_text(
        {"cell_type": "cancer", "oxygen": float("nan")})
    assert "not modelled" in text and "nan" not in text.lower()


# ── the colourbar admits the scale is fitted ─────────────────────────


@pytest.mark.parametrize("color_by", sorted(FITTED))
def test_the_colourbar_says_the_scale_is_fitted(color_by):
    cells = _cells([0.5], color_by)
    marker = CellPopulationRenderer().render(cells, color_by=color_by).data[0].marker
    title = marker.colorbar.title.text
    assert "fits this frame" in title, (
        f"{color_by}'s colourbar reads {title!r}, which invites the reading "
        "that the same colour means the same level in the next frame")


@pytest.mark.parametrize("color_by", sorted(FITTED))
def test_these_three_are_still_fitted_and_mhc1_is_not(color_by):
    """The decision this file records, stated as the assertion.

    If a unit convention is ever settled for one of these, this is the
    test that should fail and be replaced by a domain.
    """
    cells = _cells([0.5], color_by)
    marker = CellPopulationRenderer().render(cells, color_by=color_by).data[0].marker
    assert marker.cmin is None and marker.cmax is None

    mhc1 = CellPopulationRenderer().render(
        [{"position": (0.0, 0.0, 0.0), "cell_type": "cancer", "phase": "G1",
          "alive": True, "mhc1_expression": 0.3}], color_by="mhc1").data[0].marker
    assert (mhc1.cmin, mhc1.cmax) == (0.0, 1.0), (
        "mhc1 lost its fixed domain, which is the one view that has one")


def test_the_engine_really_has_two_oxygen_unit_conventions():
    """The reason oxygen is not pinned, asserted against the engine.

    Not a comment: if the field path is ever converted to the Krogh
    path's units, this fails and oxygen can take a fixed domain.
    """
    from cognisom.core import metabolism
    from cognisom.modules import vascular_module

    # The Krogh path's own ceiling is a fraction of atmosphere.
    assert metabolism.O2_REFERENCE == pytest.approx(0.21)
    # ... and the field path's code states its units in mmHg.
    assert "mmHg" in vascular_module.VascularModule._field_oxygen.__doc__
