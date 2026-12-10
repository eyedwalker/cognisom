"""The MHC-I view's colour must mean a level, not a rank in the frame.

``CellPopulationRenderer`` passed MHC-I to Plotly with no ``cmin``/``cmax``,
so the colourscale was fitted to whatever cells happened to be in the frame.
Three consequences, and the third is the serious one:

* a tumour measured at 0.312-0.329 -- a spread of 0.017 -- painted the full
  dark-to-bright range, and looked identical to a population genuinely
  spanning 0.05 to 1.0;
* the same colour meant different levels in two frames of one run, so
  nothing could be compared across time, between arms, or between runs;
* cancer cells span 0.112-0.300 and immune cells 0.373-1.000
  (:mod:`cognisom.core.antigen_presentation`), so in a cancer-dominated
  frame the MOST immune-escaped cells came out brightest. The reading of the
  one variable this platform exists to study was inverted.

A fixed domain is correct here and loses nothing, which this file checks
against the engine rather than asserting: MHC-I is the product of an
archetype baseline (max 1.0) and a hypoxic factor that only multiplies
downwards, and IFN-gamma upregulation is explicitly not modelled.

Separately, a cell carrying no MHC-I value was coloured **1.0** -- the most
flattering reading available, "presents normally to a T cell", for a cell
whose presentation was never modelled.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from cognisom.core import antigen_presentation as ap
from cognisom.visualization.cell_renderer import CellPopulationRenderer

# Measured on a real run; see the hypoxic-band work. The point of this
# fixture is that it is nearly uniform.
TIGHT = [0.312, 0.318, 0.321, 0.329]
WIDE = [0.05, 0.40, 0.80, 1.00]


def _cells(values):
    """One cell per value; ``None`` means the key is absent entirely."""
    return [
        {"position": (i * 10.0, 0.0, 0.0), "cell_type": "cancer",
         "phase": "G1", "alive": True,
         **({} if v is None else {"mhc1_expression": v})}
        for i, v in enumerate(values)
    ]


def _marker(values, color_by="mhc1"):
    return CellPopulationRenderer().render(
        _cells(values), color_by=color_by).data[0].marker


# ── the domain is fixed, and fixed to the right thing ────────────────


def test_the_engine_cannot_produce_mhc1_above_one():
    """So pinning cmax at 1.0 clamps nothing real.

    If IFN-gamma upregulation is ever modelled this fails, which is the
    moment the fixed ceiling would need revisiting.
    """
    o2 = np.linspace(0.0, 1.0, 501)
    worst = -np.inf
    for archetype in sorted(ap.BASELINE) + [99]:   # 99 = an unknown type
        level = ap.surface_level(o2, np.full(o2.shape, archetype))
        worst = max(worst, float(level.max()))
        assert float(level.min()) >= 0.0
    assert worst <= 1.0, f"MHC-I now reaches {worst}; the [0,1] domain clamps it"
    # Approached, never attained: the hypoxic factor is a Hill function, so
    # the ceiling is a limit (0.999997 at this sweep's top, not 1.0). Hence a
    # loose floor -- a tight one pins the asymptote rather than the claim,
    # which is that the top of the scale is still the unperturbed level.
    assert worst > 0.99, (
        f"nothing approaches 1.0 any more (best {worst}) -- is the top of "
        "the scale still the unperturbed level?")


def test_a_nearly_uniform_tumour_is_not_spread_across_the_scale():
    m = _marker(TIGHT)
    assert (m.cmin, m.cmax) == (0.0, 1.0)


def test_two_different_populations_share_one_scale():
    """The comparability claim, stated as the equality it depends on."""
    assert _marker(TIGHT).cmin == _marker(WIDE).cmin
    assert _marker(TIGHT).cmax == _marker(WIDE).cmax


def _luminance(css):
    """Relative luminance of a '#rrggbb' or 'rgb(r,g,b)' colour."""
    css = css.strip()
    if css.startswith("#"):
        r, g, b = (int(css[i:i + 2], 16) for i in (1, 3, 5))
    else:
        r, g, b = (int(float(v)) for v in css[css.index("(") + 1:css.index(")")].split(","))
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0


def test_escaped_cells_render_darker_than_presenting_ones():
    """Direction: low MHC-I must not come out brightest.

    This has to read the COLOURSCALE, not the colour values. An earlier
    version of this test compared the values Plotly is handed (0.12 < 1.00)
    against the domain -- which is true however the scale maps them, so
    swapping "Viridis" for "Viridis_r" passed it while making the most
    immune-escaped cells the brightest on screen. That is the exact
    inversion this file exists to prevent, so the assertion is now on the
    rendered endpoints.
    """
    m = _marker([0.12, 1.00])          # an escaped cancer cell, and an immune cell
    stops = m.colorscale
    assert stops, "no resolved colourscale to check"
    bottom, top = _luminance(stops[0][1]), _luminance(stops[-1][1])
    assert bottom < top, (
        f"the scale runs bright->dark (bottom {bottom:.3f}, top {top:.3f}): "
        "low MHC-I would render brightest, inverting immune escape")
    # The two ends must also be far enough apart to read as different.
    assert top - bottom > 0.3, f"only {top - bottom:.3f} luminance between ends"

    # And the values themselves still sit the right way round in the domain.
    low, high = m.color
    assert m.cmin <= low < high <= m.cmax


def test_the_colourbar_says_what_one_means():
    assert "unperturbed" in _marker(TIGHT).colorbar.title.text


# ── an unmodelled cell is not drawn as fully visible ────────────────


def test_a_cell_with_no_mhc1_is_not_coloured_as_presenting():
    """It used to be 1.0. Now it leaves the colourscale entirely."""
    fig = CellPopulationRenderer().render(_cells([0.3, None, 0.9]), color_by="mhc1")
    served = json.loads(fig.to_json())["data"][0]["marker"]["color"]
    assert served == [0.3, None, 0.9], served
    assert 1.0 not in [v for v in served if v is not None]


def _mhc1_line(cell):
    """The hover's MHC-I line alone.

    Per-line, not a substring search over the whole hover. The original
    version of this test asserted ``"not modelled" not in zero`` across
    the entire text, which held only while MHC-I was the one quantity
    that said it: once oxygen, glucose and ATP stopped substituting
    flattering defaults for missing values and said "not modelled" too,
    a cell with a real MHC-I of 0.0 tripped it. The assertion was always
    meant to be about the MHC-I line.
    """
    text = CellPopulationRenderer._hover_text(cell)
    lines = [l for l in text.split("<br>") if l.startswith("MHC-I:")]
    assert len(lines) == 1, (lines, text)
    return lines[0]


def test_the_hover_distinguishes_unmodelled_from_zero():
    """0.0 MHC-I is complete immune escape -- a real measurement. "Not
    modelled" is a different statement and must read differently."""
    unmodelled = _mhc1_line({"cell_type": "cancer",
                             "mhc1_expression": float("nan")})
    assert "not modelled" in unmodelled

    zero = _mhc1_line({"cell_type": "cancer", "mhc1_expression": 0.0})
    assert "0.00" in zero and "not modelled" not in zero


# ── the rest of the renderer is untouched ───────────────────────────


@pytest.mark.parametrize("color_by", ["oxygen", "glucose", "atp"])
def test_the_other_continuous_views_still_fit_their_data(color_by):
    """This change must not silently pin scales nobody asked about.

    These three carry the same fitted-scale problem and the same flattering
    defaults (oxygen defaults to 0.21 -- arterial), but fixing them is a
    separate decision about each quantity's range, not a side effect here.
    """
    cells = [{"position": (0.0, 0.0, 0.0), "cell_type": "normal", "phase": "G1",
              "alive": True, "oxygen": 0.1, "glucose": 3.0, "atp": 700}]
    m = CellPopulationRenderer().render(cells, color_by=color_by).data[0].marker
    assert m.cmin is None and m.cmax is None


@pytest.mark.parametrize("color_by", ["type", "phase"])
def test_the_categorical_views_still_group_into_traces(color_by):
    renderer = CellPopulationRenderer()
    fig = renderer.render(renderer.generate_demo_cells(3, 3, 3), color_by=color_by)
    assert len(fig.data) > 1
    for trace in fig.data:
        assert isinstance(trace.marker.color, str)


def test_a_real_engine_frame_renders_through_this_path():
    """The dashboard feeds `get_inspection_history()` cells straight in, and
    that builder writes the engine's own column under `mhc1_expression`.
    Values from the engine must land inside the fixed domain."""
    o2 = np.array([0.02, 0.21, 0.21])
    types = np.array([5, 5, 6])                  # two cancer, one T cell
    levels = ap.surface_level(o2, types)
    m = _marker([float(v) for v in levels])
    assert all(m.cmin <= v <= m.cmax for v in m.color), (list(m.color), m.cmin, m.cmax)
