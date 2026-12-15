"""
3D Cell Population Renderer
============================

Renders cell populations as interactive 3D scatter plots.
Each cell is a sphere colored by type, phase, or metabolic state.
"""

import numpy as np
import plotly.graph_objects as go
from typing import Dict, List, Optional, Any, Tuple


# Color palettes
CELL_TYPE_COLORS = {
    "normal": "#4CAF50",
    "cancer": "#F44336",
    "immune": "#2196F3",
    "t_cell": "#2196F3",
    "nk_cell": "#9C27B0",
    "macrophage": "#FF9800",
    "fibroblast": "#795548",
    "endothelial": "#00BCD4",
    "stem": "#E91E63",
    "dead": "#9E9E9E",
}

PHASE_COLORS = {
    "G1": "#4CAF50",
    "S": "#2196F3",
    "G2": "#FF9800",
    "M": "#F44336",
    "G0": "#9E9E9E",
}


#: Continuous per-cell quantities whose ABSENCE used to be drawn as the
#: most flattering value available: oxygen defaulted to 0.21 (arterial),
#: glucose to 5.0 (blood) and ATP to 1000 (the seeded pool). A cell the
#: engine never gave a value is not a well-supplied cell, and three
#: defaults said it was. NaN serialises to null, so Plotly leaves the
#: marker off the colourscale instead of placing it at the top.
def _levels(cells, key):
    """``key`` off every cell, with NaN where the engine recorded none."""
    out = []
    for c in cells:
        v = c.get(key)
        out.append(float("nan") if v is None else float(v))
    return out

def _hover_level(cell, key, label, places):
    """One hover line, distinguishing "not modelled" from a low value.

    ``f"{cell.get('oxygen', 0):.3f}"`` printed **0.000** for a cell the
    engine never gave an oxygen value -- anoxic, which is the reading that
    kills a cell, for missing data. A NaN that reached it printed "nan".
    """
    v = cell.get(key)
    if v is None or v != v:
        return f"{label}: not modelled"
    return f"{label}: {float(v):.{places}f}"


class CellPopulationRenderer:
    """Render cell populations as interactive 3D Plotly figures.

    Example:
        renderer = CellPopulationRenderer()
        fig = renderer.render(cells, color_by="type")
        st.plotly_chart(fig)
    """

    def render(
        self,
        cells: List[Dict[str, Any]],
        color_by: str = "type",
        size_by: str = "fixed",
        show_dead: bool = False,
        highlight_mutations: bool = False,
        camera: Optional[Dict] = None,
        title: str = "Cell Population",
    ) -> go.Figure:
        """Render cells as 3D scatter plot.

        Args:
            cells: List of cell dicts with keys: position, cell_type, phase,
                   alive, oxygen, glucose, atp, mhc1_expression, mutations.
            color_by: 'type', 'phase', 'oxygen', 'glucose', 'atp', 'mhc1'.
            size_by: 'fixed', 'volume', 'atp'.
            show_dead: Include dead cells (gray, transparent).
            highlight_mutations: Add markers for mutated cells.
            camera: Custom camera position dict.
            title: Plot title.

        Returns:
            Plotly Figure.
        """
        if not cells:
            fig = go.Figure()
            fig.update_layout(title="No cells to display")
            return fig

        # Filter
        active = [c for c in cells if c.get("alive", True) or show_dead]
        if not active:
            fig = go.Figure()
            fig.update_layout(title="No cells to display")
            return fig

        # Extract positions
        positions = np.array([c["position"] for c in active])
        x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]

        # Colors
        colors, colorbar_title, colour_domain = self._get_colors(active, color_by)

        # Sizes
        sizes = self._get_sizes(active, size_by)

        # Hover text
        hover = [self._hover_text(c) for c in active]

        fig = go.Figure()

        if isinstance(colors[0], str):
            # Categorical colors — group by category for legend
            categories = {}
            for i, c in enumerate(active):
                cat = c.get("cell_type", "unknown") if color_by == "type" else c.get("phase", "?")
                if cat not in categories:
                    categories[cat] = {"x": [], "y": [], "z": [], "sizes": [], "hover": [], "color": colors[i]}
                categories[cat]["x"].append(x[i])
                categories[cat]["y"].append(y[i])
                categories[cat]["z"].append(z[i])
                categories[cat]["sizes"].append(sizes[i])
                categories[cat]["hover"].append(hover[i])

            for cat, data in categories.items():
                fig.add_trace(go.Scatter3d(
                    x=data["x"], y=data["y"], z=data["z"],
                    mode="markers",
                    name=cat,
                    marker=dict(
                        size=data["sizes"],
                        color=data["color"],
                        opacity=0.8,
                        line=dict(width=0.5, color="white"),
                    ),
                    text=data["hover"],
                    hoverinfo="text",
                ))
        else:
            # Continuous colorscale
            marker = dict(
                size=sizes,
                color=colors,
                colorscale="Viridis",
                opacity=0.8,
                colorbar=dict(title=colorbar_title),
                line=dict(width=0.5, color="white"),
            )
            if colour_domain is not None:
                # A fixed domain, so the colour states the level rather than
                # the cell's rank among whoever else is in the frame.
                marker["cmin"], marker["cmax"] = colour_domain
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z,
                mode="markers",
                marker=marker,
                text=hover,
                hoverinfo="text",
            ))

        # Highlight mutated cells
        if highlight_mutations:
            mutated = [c for c in active if c.get("mutations")]
            if mutated:
                m_pos = np.array([c["position"] for c in mutated])
                fig.add_trace(go.Scatter3d(
                    x=m_pos[:, 0], y=m_pos[:, 1], z=m_pos[:, 2],
                    mode="markers",
                    name="Mutated",
                    marker=dict(
                        size=8, color="rgba(0,0,0,0)",
                        line=dict(width=2, color="#FFD700"),
                        symbol="diamond",
                    ),
                    text=[", ".join(c.get("mutations", [])) for c in mutated],
                    hoverinfo="text",
                ))

        # Layout
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title="X (um)",
                yaxis_title="Y (um)",
                zaxis_title="Z (um)",
                aspectmode="data",
            ),
            height=600,
            margin=dict(l=0, r=0, t=40, b=0),
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        )

        if camera:
            fig.update_layout(scene_camera=camera)

        return fig

    def render_from_engine(self, engine_state: Dict[str, Any], module: str = "cellular",
                           **kwargs) -> go.Figure:
        """Render directly from SimulationEngine.get_state() output."""
        module_state = engine_state.get(module, {})
        cells_raw = module_state.get("cells", [])

        if isinstance(cells_raw, dict):
            # cells is a dict of cell_id -> cell_state
            cells = []
            for cid, cs in cells_raw.items():
                if hasattr(cs, "__dict__"):
                    d = cs.__dict__.copy()
                    if hasattr(d.get("position"), "tolist"):
                        d["position"] = d["position"].tolist()
                    cells.append(d)
                elif isinstance(cs, dict):
                    cells.append(cs)
        elif isinstance(cells_raw, list):
            cells = cells_raw
        else:
            cells = []

        return self.render(cells, **kwargs)

    def _get_colors(self, cells, color_by):
        """Colours, the colourbar title, and the colour DOMAIN.

        The third element is ``(cmin, cmax)`` for a quantity whose scale
        means something absolutely, or ``None`` to let Plotly fit the
        colourscale to the data.

        ``mhc1`` must not be fitted to the data. It is a fraction of the
        cell type's unperturbed surface level -- ``core.antigen_presentation``
        documents it as "in [0, 1]", and it is the product of an archetype
        baseline (max 1.0) and a hypoxic factor that only multiplies
        downwards, with IFN-gamma upregulation explicitly not modelled, so
        it cannot exceed 1. Fitted to the data instead, the colour encoded
        each cell's RANK WITHIN THE FRAME:

        * a tumour measured at 0.312-0.329 -- a spread of 0.017 -- painted
          the full dark-to-bright range, and looked identical to a
          population genuinely spanning 0.05 to 1.0;
        * cancer cells span 0.112-0.300 and immune cells 0.373-1.000, so in
          a cancer-dominated frame the MOST immune-escaped cells rendered
          brightest. That inverts the reading of the one variable this
          platform exists to study;
        * and the same colour meant different levels in two frames of one
          run, so nothing could be compared across time, arms or runs.
        """
        if color_by == "type":
            return [CELL_TYPE_COLORS.get(c.get("cell_type", "normal"), "#9E9E9E")
                    for c in cells], "Cell Type", None
        elif color_by == "phase":
            return [PHASE_COLORS.get(c.get("phase", "G1"), "#9E9E9E")
                    for c in cells], "Phase", None
        elif color_by == "oxygen":
            # Oxygen, glucose and ATP share MHC-I's old defect -- the
            # colour is a rank within the frame -- but none of the three
            # can be given a fixed domain from what the renderer is
            # handed, and each for its own checked reason. They stay
            # fitted, and the title says so rather than letting a fitted
            # scale read as an absolute one.
            #
            # OXYGEN: the engine has more than one unit convention for it.
            # The Krogh path writes a fraction of atmosphere, clamped to
            # the run's arterial_O2 (vascular_module, default 0.21); the
            # field path writes the oxygen field's own units, and that
            # code documents its minimum as "14.06 mmHg". cell["oxygen"]
            # arrives here with no unit tag, so a domain of (0, 0.21)
            # would leave every mmHg run saturated solid at the top --
            # worse than fitting, not better.
            return (_levels(cells, "oxygen"), "O2 (scale fits this frame)", None)
        elif color_by == "glucose":
            # GLUCOSE: one unit throughout (mM), but the ceiling is a run
            # parameter -- delivery drives each cell asymptotically toward
            # arterial_glucose (default 5.0, blood). Pinning 5.0 would
            # clip any run configured above it.
            return (_levels(cells, "glucose"),
                    "Glucose, mM (scale fits this frame)", None)
        elif color_by == "atp":
            # ATP: no absolute scale exists to pin. CellularModule's
            # _update_metabolism accumulates it (+100/h aerobic, +50/h
            # glycolytic), floors it at zero and never caps it, in no
            # stated unit. The default 1000.0 is a seed value, not a
            # maximum.
            return (_levels(cells, "atp"), "ATP (scale fits this frame)", None)
        elif color_by == "mhc1":
            # A cell carrying no MHC-I value is NOT drawn as fully visible.
            # The old default was 1.0, which is the most flattering reading
            # available -- "this cell presents normally to a T cell" -- for
            # a cell whose presentation was never modelled. NaN serialises
            # to null, so Plotly leaves the marker off the colourscale
            # rather than placing it at the top of one.
            return ([float(c["mhc1_expression"]) if c.get("mhc1_expression") is not None
                     else float("nan") for c in cells],
                    "MHC-I surface (1 = unperturbed)", (0.0, 1.0))
        else:
            return ["#4CAF50"] * len(cells), "", None

    def _get_sizes(self, cells, size_by):
        if size_by == "volume":
            # Larger cells get bigger markers
            return [max(3, min(12, c.get("volume", 1.0) * 5)) for c in cells]
        elif size_by == "atp":
            atps = [c.get("atp", 1000) for c in cells]
            max_atp = max(atps) if atps else 1
            return [max(3, v / max(max_atp, 1) * 10) for v in atps]
        return [6] * len(cells)

    @staticmethod
    def _hover_text(cell):
        lines = [
            f"Type: {cell.get('cell_type', '?')}",
            f"Phase: {cell.get('phase', '?')}",
            _hover_level(cell, "oxygen", "O2", 3),
            _hover_level(cell, "glucose", "Glucose", 2),
            _hover_level(cell, "atp", "ATP", 0),
        ]
        if cell.get("mutations"):
            lines.append(f"Mutations: {', '.join(cell['mutations'])}")
        mhc1 = cell.get("mhc1_expression")
        if mhc1 is not None:
            # A NaN here means presentation was not modelled for this cell.
            # Saying so beats printing "MHC-I: nan", and beats omitting the
            # line, which reads as a cell that simply has no MHC-I.
            lines.append("MHC-I: not modelled" if mhc1 != mhc1
                         else f"MHC-I: {mhc1:.2f} of unperturbed")
        return "<br>".join(lines)

    @staticmethod
    def generate_demo_cells(n_normal=60, n_cancer=20, n_immune=10, seed=42):
        """INVENTED cells, for exercising the renderer. Not a run.

        Positions, types, cycle phases and per-cell metabolic state all
        come from a seeded generator. No module produced any of it.

        ANY CALLER THAT DISPLAYS THIS MUST SAY SO ON THE SAME SCREEN.
        For a run's cells use
        ``EngineRunner.get_inspection_history()``, whose frames carry
        the recorded per-cell state -- and NaN, not a flattering
        default, wherever a quantity was not modelled.
        """
        rng = np.random.default_rng(seed)
        cells = []

        # Normal cells — ring
        for i in range(n_normal):
            angle = 2 * np.pi * i / n_normal
            r = 50
            cells.append({
                "cell_id": i,
                "position": [100 + r * np.cos(angle) + rng.normal(0, 3),
                             100 + r * np.sin(angle) + rng.normal(0, 3),
                             50 + rng.normal(0, 5)],
                "cell_type": "normal",
                "phase": rng.choice(["G1", "S", "G2", "M"], p=[0.5, 0.2, 0.2, 0.1]),
                "alive": True,
                "oxygen": 0.18 + rng.normal(0, 0.02),
                "glucose": 4.5 + rng.normal(0, 0.3),
                "atp": 900 + rng.normal(0, 100),
                "mhc1_expression": 0.9 + rng.normal(0, 0.05),
                "mutations": [],
            })

        # Cancer cells — cluster
        for i in range(n_cancer):
            cells.append({
                "cell_id": n_normal + i,
                "position": [120 + rng.normal(0, 10),
                             120 + rng.normal(0, 10),
                             50 + rng.normal(0, 5)],
                "cell_type": "cancer",
                "phase": rng.choice(["G1", "S", "G2", "M"], p=[0.3, 0.3, 0.2, 0.2]),
                "alive": True,
                "oxygen": 0.08 + rng.normal(0, 0.02),
                "glucose": 2.0 + rng.normal(0, 0.5),
                "atp": 600 + rng.normal(0, 100),
                "mhc1_expression": 0.3 + rng.normal(0, 0.1),
                "mutations": [["PTEN_loss"], ["TP53_R175H"], ["AR_amplification"], []][
                    rng.choice(4, p=[0.3, 0.2, 0.2, 0.3])
                ],
            })

        # Immune cells — scattered
        for i in range(n_immune):
            cells.append({
                "cell_id": n_normal + n_cancer + i,
                "position": [100 + rng.normal(0, 40),
                             100 + rng.normal(0, 40),
                             50 + rng.normal(0, 10)],
                "cell_type": rng.choice(["t_cell", "nk_cell", "macrophage"]),
                "phase": "G0",
                "alive": True,
                "oxygen": 0.15 + rng.normal(0, 0.03),
                "glucose": 3.5 + rng.normal(0, 0.5),
                "atp": 800 + rng.normal(0, 100),
                "mhc1_expression": 1.0,
                "mutations": [],
            })

        return cells
