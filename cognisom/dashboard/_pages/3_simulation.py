"""Simulation page - Real 9-module engine with interactive visualization."""

import sys
from pathlib import Path

_project_root = str(Path(__file__).resolve().parent.parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import streamlit as st
from cognisom.dashboard.page_config import safe_set_page_config
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

safe_set_page_config(page_title="Simulation | Cognisom", page_icon="🧬", layout="wide")

from cognisom.auth.middleware import streamlit_page_gate
user = streamlit_page_gate("3_simulation")

from cognisom.dashboard.engine_runner import (
    DEATH_CAUSE_LABELS, EngineRunner, SCENARIOS)
from cognisom.dashboard.sim_request import (
    TISSUE_CHOICES, TISSUE_LABELS, describe_subject, patient_from_session,
    presentation_lines, tissue_caption)

# ── Page header ──────────────────────────────────────────────────────

st.title("9-Module Simulation Engine")
st.markdown(
    "Run the **real** multi-scale cellular simulation — cellular dynamics, "
    "immune surveillance, vascular O2 delivery, lymphatic metastasis, "
    "epigenetic silencing, circadian gating, morphogen gradients, and more."
)

# ── Sidebar: Scenario & Parameters ──────────────────────────────────

st.sidebar.header("Simulation Setup")

scenario = st.sidebar.selectbox(
    "Scenario",
    list(SCENARIOS.keys()),
    help="Preset parameter combinations for common experimental conditions",
)
st.sidebar.caption(SCENARIOS[scenario]["desc"])

st.sidebar.markdown("---")
st.sidebar.subheader("Time")
# The ceiling was 24 h and the default 4 h, which put every interesting
# event out of reach: immune activations start around 6 h, the first T-cell
# kills land near 24 h, and a user could not select past the point where
# anything happens. 72 h costs about 45 s to run; the caption says so rather
# than letting a user discover it by waiting.
duration = st.sidebar.slider("Duration (hours)", 1.0, 72.0, 24.0, step=0.5)
st.sidebar.caption(
    "Immune cells need ~6 h to find a tumour and ~24 h to kill. Runs under "
    "6 h are expected to look quiet. 24 h takes ~15 s, 72 h about ~45 s."
)
dt = st.sidebar.select_slider("dt (hours)", options=[0.01, 0.02, 0.05, 0.1], value=0.05)

st.sidebar.markdown("---")
st.sidebar.subheader("Modules")
mod_cellular = st.sidebar.checkbox("Cellular", value=True, help="Cell division, metabolism, death")
mod_immune = st.sidebar.checkbox("Immune", value=True, help="T cells, NK cells, macrophages")
mod_vascular = st.sidebar.checkbox("Vascular", value=True, help="Blood vessels, O2/glucose delivery")
mod_lymphatic = st.sidebar.checkbox("Lymphatic", value=True, help="Lymph drainage, metastasis")
mod_molecular = st.sidebar.checkbox("Molecular", value=True, help="Gene expression, exosomes")
mod_spatial = st.sidebar.checkbox("Spatial", value=True, help="3D diffusion fields")
mod_epigenetic = st.sidebar.checkbox("Epigenetic", value=True, help="Methylation, gene silencing")
mod_circadian = st.sidebar.checkbox("Circadian", value=True, help="24h oscillators")
mod_morphogen = st.sidebar.checkbox("Morphogen", value=True, help="Secreted chemokine gradient: tumour cells secrete, it diffuses and decays, immune cells patrol up it")
mod_mechanics = st.sidebar.checkbox("Mechanics", value=False, help="Contact and adhesion between tissue cells (repulsion 100 pN/um, adhesion 10 pN/um -- placeholders, unsourced). Off by default; on, overlapping cells push apart.")
mod_ar = st.sidebar.checkbox("AR / PSA", value=True, help="The library-sourced androgen receptor pathway in every cell, driven by that cell's tissue DHT (from the testosterone field). PSA is the readout; with K_psa = 0.5 nM the induction is near-saturated, so castration moves it ~10%.")

modules_enabled = {
    "cellular": mod_cellular, "immune": mod_immune,
    "vascular": mod_vascular, "lymphatic": mod_lymphatic,
    "molecular": mod_molecular, "spatial": mod_spatial,
    "epigenetic": mod_epigenetic, "circadian": mod_circadian,
    "morphogen": mod_morphogen, "cell_mechanics": mod_mechanics, "ar_signaling": mod_ar,
}
n_enabled = sum(modules_enabled.values())
st.sidebar.caption(f"{n_enabled} / 11 modules enabled")

st.sidebar.markdown("---")
st.sidebar.subheader("Tissue geometry")
# The default was the only option, and it is the one that is
# geometrically wrong: the slab fills every lattice site, while a real
# open prostate section fills about 0.60 of a close packing. The
# section layout shipped and was tested; no page ever offered it.
tissue = st.sidebar.selectbox(
    "Layout",
    list(TISSUE_CHOICES),
    format_func=lambda t: TISSUE_LABELS[t],
    help="Where the cells sit relative to one another. This decides how "
         "many neighbours each cell has, so it changes every "
         "contact-mediated effect: immune killing, ECM, local oxygen.",
)
st.sidebar.caption(tissue_caption(tissue))

# ── Whose genome ─────────────────────────────────────────────────────
#
# The point of the whole join. A run with no patient loaded is not an
# error -- it is a run about nobody, and until this panel existed
# nothing on screen said so. The engine quietly gave every cancer cell
# the placeholder KRAS_G12D driver on a generic HLA panel, so a result
# screenshot could not be attributed to anyone. Stated BEFORE the
# button, because a 24 h run costs ~15 s and being told afterwards is
# too late to act on.
subject = describe_subject(patient_from_session(st.session_state))

st.divider()
if subject.personalised:
    st.success(f"**{subject.headline}**")
else:
    st.warning(f"**{subject.headline}**")
for _note in subject.caveats:
    st.caption(f"\u26a0\ufe0e {_note}")

if not subject.personalised:
    st.caption(
        "To personalise: build a profile on **Genomic Twin**, **Real "
        "Patient** or **Parabricks**. This page reads the same profile "
        "those pages store, so a run started after one of them is about "
        "that patient."
    )
elif subject.mutation_labels or subject.skipped:
    with st.expander(
            f"What crosses into the engine — "
            f"{len(subject.mutation_labels)} carried, "
            f"{len(subject.skipped)} left out"):
        if subject.mutation_labels:
            st.markdown("**Carried by every founding cancer cell**")
            st.code("\n".join(subject.mutation_labels), language=None)
        st.markdown(
            "**HLA class I** — "
            + ("typed from this patient's reads"
               if subject.hla_measured else
               "not read-derived, so NK licensing refuses it")
        )
        st.code(", ".join(subject.hla_alleles) or "none", language=None)
        if subject.skipped:
            st.markdown("**Left out, each with its reason**")
            for _g, _ch, _why in subject.skipped:
                st.caption(f"`{_g} {_ch}` — {_why}")
        # The one place a genome reaches cell DEATH rather than
        # presentation, so it is stated in the same expander and both
        # ways round -- "no blocker found" is an absence of measurement,
        # not a negative result.
        if subject.castration_note:
            st.markdown("**Castration-induced apoptosis**")
            if subject.castration_blockers:
                st.warning(subject.castration_note)
            else:
                st.info(subject.castration_note)

run_btn = st.button("Run Simulation", type="primary", use_container_width=True)

if run_btn or st.session_state.get("sim_engine_ran"):
    if run_btn:
        runner = EngineRunner(
            dt=dt, duration=duration, scenario=scenario,
            modules_enabled=modules_enabled,
            record_interval=max(1, int(0.1 / dt)),  # ~every 0.1h
            tissue=tissue,
            # None is a legitimate value and means the generic genome.
            # The warning above has already said so.
            patient=subject.patient,
        )

        progress_bar = st.progress(0, text="Building engine...")
        runner.build()

        def _progress(current, total):
            frac = current / total
            progress_bar.progress(frac, text=f"Simulating... {frac*100:.0f}%  (t={current*dt:.2f}h)")

        runner.run(progress_callback=_progress)
        progress_bar.progress(1.0, text="Simulation complete.")

        # Cache in session.
        #
        # The runner itself is stored under the same key the 3D
        # Visualization page uses, so a run started here is visible to
        # the Scientific Inspector, Lineage Tree, Cell Population and USD
        # export tabs there. Without it those tabs report no simulation
        # even though one just finished, because this page only stored
        # its derived outputs under its own key names.
        st.session_state["sim_runner"] = runner
        st.session_state["sim_ts"] = runner.get_time_series()
        st.session_state["sim_events"] = runner.event_log
        st.session_state["sim_event_summary"] = runner.get_event_summary()
        # What killed each cell, read off the events rather than a
        # counter, and the departures kept apart from them.
        st.session_state["sim_deaths_by_cause"] = runner.deaths_by_cause()
        st.session_state["sim_deaths_cancer"] = runner.deaths_by_cause(
            cell_type="cancer")
        st.session_state["sim_departures"] = runner.departures_by_destination()
        st.session_state["sim_key_events"] = runner.get_key_events()
        st.session_state["sim_cell_snaps"] = runner.cell_snapshots
        st.session_state["sim_final"] = runner.get_final_state()
        st.session_state["sim_scenario"] = scenario
        # Stored with the run, not recomputed on rerun: the results
        # below belong to the patient who was loaded when the button
        # was pressed, which is not necessarily the one loaded now.
        st.session_state["sim_subject"] = subject
        st.session_state["sim_tissue"] = tissue
        st.session_state["sim_presentation"] = presentation_lines(
            runner.presentation_report)
        st.session_state["sim_duration"] = duration
        st.session_state["sim_dt"] = dt
        st.session_state["sim_modules"] = modules_enabled
        st.session_state["sim_engine_ran"] = True
        st.session_state.pop("sim_usd_bytes", None)   # a new run, a new timeline

    # ── Retrieve cached data ─────────────────────────────────────
    ts = st.session_state["sim_ts"]
    events = st.session_state["sim_events"]
    event_summary = st.session_state["sim_event_summary"]
    key_events = st.session_state["sim_key_events"]
    cell_snaps = st.session_state["sim_cell_snaps"]
    final = st.session_state["sim_final"]
    sim_scenario = st.session_state["sim_scenario"]

    time_arr = ts["time"]

    # ══════════════════════════════════════════════════════════════
    # HEADLINE METRICS
    # ══════════════════════════════════════════════════════════════

    st.subheader(f"Results — {sim_scenario}")

    # Attribution for every number below. Without it a screenshot of
    # these metrics cannot be traced to a patient or a geometry.
    _subj = st.session_state.get("sim_subject")
    _tis = st.session_state.get("sim_tissue", "slab")
    if _subj is not None:
        st.caption(f"{_subj.headline}  ·  {TISSUE_LABELS.get(_tis, _tis)}")
    for _line in st.session_state.get("sim_presentation") or []:
        st.caption(_line)
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Cancer Cells", f"{ts['n_cancer'][-1]}",
              delta=f"{ts['n_cancer'][-1] - ts['n_cancer'][0]:+d}")
    m2.metric("Normal Cells", f"{ts['n_normal'][-1]}")
    m3.metric("Immune Kills", f"{ts['total_kills'][-1]}")
    m4.metric("Metastases", f"{ts['total_metastases'][-1]}")
    m5.metric("Hypoxic Cells", f"{ts['hypoxic_regions'][-1]}")
    m6.metric("Events", f"{len(events)}")

    st.divider()

    # ══════════════════════════════════════════════════════════════
    # TIME-SERIES PLOTS
    # ══════════════════════════════════════════════════════════════

    st.subheader("Simulation Dynamics (Real Engine)")

    fig = make_subplots(
        rows=4, cols=2,
        subplot_titles=(
            "Cell Populations", "Immune System",
            "Oxygen & Metabolism", "Metastasis & Lymphatic",
            "Epigenetic Changes", "Event Accumulation",
            "Tissue DHT (nM)", "PSA — per-cell AR model",
        ),
        vertical_spacing=0.08, horizontal_spacing=0.08,
    )

    # 1. Cell populations
    fig.add_trace(go.Scatter(x=time_arr, y=ts["n_cancer"], name="Cancer",
                             line=dict(color="#e74c3c", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=time_arr, y=ts["n_normal"], name="Normal",
                             line=dict(color="#2ecc71", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=time_arr, y=ts["n_cells"], name="Total",
                             line=dict(color="#95a5a6", width=1, dash="dot")), row=1, col=1)

    # 2. Immune
    fig.add_trace(go.Scatter(x=time_arr, y=ts["n_immune"], name="Immune Total",
                             line=dict(color="#3498db", width=2)), row=1, col=2)
    fig.add_trace(go.Scatter(x=time_arr, y=ts["n_activated"], name="Activated",
                             line=dict(color="#e67e22", width=2)), row=1, col=2)
    fig.add_trace(go.Scatter(x=time_arr, y=ts["total_kills"], name="Cumulative Kills",
                             line=dict(color="#9b59b6", width=2), fill="tozeroy",
                             fillcolor="rgba(155,89,182,0.15)"), row=1, col=2)
    # Heritable immune escape. The escaped COUNT rising faster than the
    # tumour is the selection signal; a count alone cannot distinguish
    # selection from growth, so "T-cell-invisible" is plotted beside it
    # -- that is the union of the two ways out of the T-cell loop (below
    # the 0.05 recognition floor, or displaying nothing at all), not
    # just the surface one.
    fig.add_trace(go.Scatter(x=time_arr, y=ts["n_escaped"],
                             name="Escaped (MHC-I / PD-L1)",
                             line=dict(color="#16a085", width=2,
                                       dash="dash")), row=1, col=2)
    fig.add_trace(go.Scatter(x=time_arr, y=ts["n_tcell_invisible"],
                             name="T-cell-invisible",
                             line=dict(color="#d35400", width=1,
                                       dash="dot")), row=1, col=2)

    # 3. Oxygen
    fig.add_trace(go.Scatter(x=time_arr, y=ts["avg_cell_O2"], name="Avg Cell O2",
                             line=dict(color="#2980b9", width=2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=time_arr, y=ts["avg_cell_glucose"], name="Avg Glucose",
                             line=dict(color="#27ae60", width=2)), row=2, col=1)
    fig.add_hline(y=0.05, line_dash="dash", line_color="red",
                  annotation_text="Hypoxia threshold", row=2, col=1)

    # 4. Metastasis
    fig.add_trace(go.Scatter(x=time_arr, y=ts["total_metastases"], name="Metastases",
                             line=dict(color="#c0392b", width=3)), row=2, col=2)
    fig.add_trace(go.Scatter(x=time_arr, y=ts["cancer_in_vessels"], name="Cancer in Lymph",
                             line=dict(color="#e74c3c", width=1, dash="dot")), row=2, col=2)
    fig.add_trace(go.Scatter(x=time_arr, y=ts["immune_in_vessels"], name="Immune in Lymph",
                             line=dict(color="#3498db", width=1, dash="dot")), row=2, col=2)

    # 5. Epigenetic
    fig.add_trace(go.Scatter(x=time_arr, y=ts["avg_methylation"], name="Avg Methylation",
                             line=dict(color="#8e44ad", width=2)), row=3, col=1)
    fig.add_trace(go.Scatter(x=time_arr, y=ts["silenced_genes"], name="Silenced Genes",
                             line=dict(color="#c0392b", width=2)), row=3, col=1)

    # 7. Androgen: free testosterone at the wall sets tissue DHT per cell
    # (Titus 13.7 nM eugonadal; castration leaves ~25%, Page/Nishiyama).
    fig.add_trace(go.Scatter(x=time_arr, y=ts["avg_dht_nM"], name="Tissue DHT",
                             line=dict(color="#b9770e", width=2)), row=4, col=1)
    fig.add_hline(y=13.7, line_dash="dash", line_color="#b9770e",
                  annotation_text="Titus 2005, benign", row=4, col=1)
    # 8. PSA from the per-cell AR pathway. With K_psa = 0.5 nM the
    # induction is near-saturated, so castration moves it ~10%.
    fig.add_trace(go.Scatter(x=time_arr, y=ts["avg_psa"], name="PSA per cell",
                             line=dict(color="#6c3483", width=2)), row=4, col=2)
    # The number a clinic follows is the tumour's total, which falls with
    # the cell count as much as with the level per cell.
    fig.add_trace(go.Scatter(x=time_arr, y=ts["psa_cancer_total"], name="PSA, tumour total",
                             line=dict(color="#c0392b", width=2, dash="dot")), row=4, col=2)

    # 6. Events accumulation
    div_arr = ts["total_divisions"]
    death_arr = ts["total_deaths"]
    trans_arr = ts["total_transformations"]
    fig.add_trace(go.Scatter(x=time_arr, y=div_arr, name="Divisions",
                             line=dict(color="#2ecc71", width=2)), row=3, col=2)
    fig.add_trace(go.Scatter(x=time_arr, y=death_arr, name="Deaths",
                             line=dict(color="#e74c3c", width=2)), row=3, col=2)
    fig.add_trace(go.Scatter(x=time_arr, y=trans_arr, name="Transformations",
                             line=dict(color="#f39c12", width=2)), row=3, col=2)

    fig.update_xaxes(title_text="Time (hours)", row=3)
    fig.update_layout(height=1160, showlegend=True,
                      legend=dict(orientation="h", yanchor="bottom", y=-0.08))
    st.plotly_chart(fig, use_container_width=True)

    # ══════════════════════════════════════════════════════════════
    # WHY CELLS DIED
    # ══════════════════════════════════════════════════════════════
    #
    # The engine has always named the cause at the moment of death;
    # until this section nothing carried it out to a reader, so a run
    # reported "41 deaths" and left the mechanism in the event log.
    #
    # The division count sits beside the breakdown deliberately. A drug
    # that works by slowing the cycle kills almost nobody directly --
    # on the shipped ring with immune cells on, androgen deprivation
    # produces a tumour a fraction of the size with NO withdrawal
    # deaths at all, because the cells that would have died of it were
    # killed by a T cell first, or were never born. A death breakdown
    # alone would read as "the drug did nothing", which is the opposite
    # of what the run shows.

    st.divider()
    st.subheader("Why cells died")

    _by_cause = st.session_state.get("sim_deaths_by_cause") or {}
    _cancer_causes = st.session_state.get("sim_deaths_cancer") or {}
    _departures = st.session_state.get("sim_departures") or {}
    _total_divisions = int(ts["total_divisions"][-1]) if len(ts["total_divisions"]) else 0

    if not _by_cause:
        st.info(
            "No cell died in this run. Deaths are reported by the mechanism "
            "that caused them, so an empty breakdown means nothing died — "
            "not that the cause is unknown."
        )
    else:
        _CAUSE_COLOURS = {
            "hypoxia": "#3498db",
            "androgen_withdrawal": "#b9770e",
            "immune_killed": "#16a085",
            "unknown": "#95a5a6",
        }
        _total = sum(_by_cause.values())
        _causes = list(_by_cause)

        cause_fig = go.Figure()
        cause_fig.add_trace(go.Bar(
            x=[_by_cause[c] for c in _causes],
            y=[DEATH_CAUSE_LABELS.get(c, c) for c in _causes],
            orientation="h",
            marker_color=[_CAUSE_COLOURS.get(c, "#7f8c8d") for c in _causes],
            text=[f"{_by_cause[c]}  ({_by_cause[c] / _total:.0%})"
                  for c in _causes],
            textposition="auto",
            hovertemplate="%{y}: %{x} cells<extra></extra>",
        ))
        cause_fig.update_layout(
            height=90 + 46 * len(_causes),
            margin=dict(l=10, r=10, t=10, b=30),
            xaxis_title="Cells",
            yaxis=dict(autorange="reversed"),
            showlegend=False,
        )
        st.plotly_chart(cause_fig, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Deaths, all causes", f"{_total}")
        c2.metric("Of those, cancer cells",
                  f"{sum(_cancer_causes.values())}")
        c3.metric("Divisions over the run", f"{_total_divisions}")

        st.caption(
            "Each count is the number of `cell_died` events carrying that "
            "cause, named by the module that killed the cell — not a "
            "post-hoc attribution. The parts sum to the engine's own death "
            "total; a test fails if they ever disagree."
        )
        st.caption(
            "**A treatment can work without appearing here.** Androgen "
            "deprivation acts mainly on the cell cycle, so its effect shows "
            "up as divisions that never happened rather than as deaths. "
            "Read this breakdown against the division count, not alone."
        )

        if _departures:
            st.caption(
                "Left the tissue alive (intravasation, not death): "
                + ", ".join(f"{n} to {where}"
                            for where, n in _departures.items())
            )

    # ══════════════════════════════════════════════════════════════
    # 3D TISSUE VIEW
    # ══════════════════════════════════════════════════════════════

    st.divider()
    st.subheader("3D Tissue View (Real Cell Positions)")

    if cell_snaps:
        # Time slider
        snap_idx = st.slider(
            "Time step", 0, len(cell_snaps) - 1, len(cell_snaps) - 1,
            help="Scrub through simulation snapshots",
        )
        snap = cell_snaps[snap_idx]

        # Build 3D figure
        fig3d = go.Figure()

        # Cells
        if snap.cell_positions is not None and len(snap.cell_positions) > 0:
            pos = snap.cell_positions
            colors = ["#e74c3c" if t == "cancer" else "#2ecc71" for t in snap.cell_types]
            sizes = [8 if t == "cancer" else 5 for t in snap.cell_types]
            hover = [
                f"Cell {cid}<br>Type: {ct}<br>Phase: {cp}<br>"
                f"O2: {co:.3f}<br>MHC-I: {cm:.2f}"
                for cid, ct, cp, co, cm in zip(
                    snap.cell_ids, snap.cell_types, snap.cell_phases,
                    snap.cell_oxygen, snap.cell_mhc1
                )
            ]
            fig3d.add_trace(go.Scatter3d(
                x=pos[:, 0], y=pos[:, 1], z=pos[:, 2],
                mode="markers",
                marker=dict(size=sizes, color=colors, opacity=0.8,
                            line=dict(width=0.5, color="white")),
                text=hover, hoverinfo="text", name="Cells",
            ))

        # Immune cells
        if snap.immune_positions is not None and len(snap.immune_positions) > 0:
            ipos = snap.immune_positions
            icolors = {
                "T_cell": "#00bcd4", "NK_cell": "#ff4081", "macrophage": "#ff9800"
            }
            ic = [icolors.get(t, "#999") for t in snap.immune_types]
            isymbols = ["diamond" if a else "circle" for a in snap.immune_activated]
            ihover = [
                f"{it} ({'ACTIVE' if ia else 'patrolling'})"
                for it, ia in zip(snap.immune_types, snap.immune_activated)
            ]
            fig3d.add_trace(go.Scatter3d(
                x=ipos[:, 0], y=ipos[:, 1], z=ipos[:, 2],
                mode="markers",
                marker=dict(size=6, color=ic, opacity=0.9, symbol=isymbols),
                text=ihover, hoverinfo="text", name="Immune",
            ))

        # Capillaries (red lines)
        for start, end in zip(snap.capillary_starts, snap.capillary_ends):
            fig3d.add_trace(go.Scatter3d(
                x=[start[0], end[0]], y=[start[1], end[1]], z=[start[2], end[2]],
                mode="lines", line=dict(color="#e74c3c", width=3),
                showlegend=False, hoverinfo="skip",
            ))

        # Lymphatics (blue lines)
        for start, end in zip(snap.lymph_starts, snap.lymph_ends):
            fig3d.add_trace(go.Scatter3d(
                x=[start[0], end[0]], y=[start[1], end[1]], z=[start[2], end[2]],
                mode="lines", line=dict(color="#2196f3", width=4),
                showlegend=False, hoverinfo="skip",
            ))

        fig3d.update_layout(
            height=600,
            scene=dict(
                xaxis_title="X (μm)", yaxis_title="Y (μm)", zaxis_title="Z (μm)",
                aspectmode="cube",
                bgcolor="#0e1117",
            ),
            margin=dict(l=0, r=0, t=30, b=0),
            title=f"Tissue at t={time_arr[min(snap_idx, len(time_arr)-1)]:.2f}h",
        )
        st.plotly_chart(fig3d, use_container_width=True)

        # Legend
        lc1, lc2, lc3, lc4 = st.columns(4)
        lc1.markdown("**Cells**: :green[Normal] / :red[Cancer]")
        lc2.markdown("**Immune**: :blue[T cell] / :red[NK] / :orange[Macrophage]")
        lc3.markdown("**Red lines**: Capillaries")
        lc4.markdown("**Blue lines**: Lymphatic vessels")

    # ══════════════════════════════════════════════════════════════
    # EVENT LOG & TIMELINE
    # ══════════════════════════════════════════════════════════════

    st.divider()
    st.subheader("Event Log")

    ev1, ev2 = st.columns([1, 2])

    with ev1:
        st.markdown("**Event Counts**")
        if event_summary:
            for etype, count in sorted(event_summary.items(), key=lambda x: -x[1]):
                label = etype.replace("_", " ").title()
                st.markdown(f"- **{label}**: {count}")
        else:
            st.info("No events recorded.")

    with ev2:
        st.markdown("**Key Events Timeline**")
        if key_events:
            event_icons = {
                "cancer_killed": "KILL",
                "metastasis_occurred": "METASTASIS",
                "cell_transformed": "TRANSFORM",
                "hypoxia_detected": "HYPOXIA",
                "immune_activated": "IMMUNE",
            }
            for ev in key_events[-30:]:  # Show last 30
                t = ev["time"]
                etype = ev["event"]
                label = event_icons.get(etype, etype)
                data = ev.get("data", {})

                detail = ""
                if etype == "cancer_killed":
                    detail = f"Cell {data.get('cell_id','')} killed by {data.get('killer_type','')}"
                elif etype == "metastasis_occurred":
                    detail = f"Cell {data.get('cell_id','')} entered lymphatic vessel {data.get('vessel_id','')}"
                elif etype == "cell_transformed":
                    detail = f"Cell {data.get('cell_id','')} transformed (mutations: {data.get('mutations',[])})"
                elif etype == "hypoxia_detected":
                    detail = f"{data.get('n_hypoxic_cells',0)} hypoxic cells ({data.get('severity','')})"
                elif etype == "immune_activated":
                    detail = f"{data.get('immune_type','')} targeting cell {data.get('target_id','')}"

                st.markdown(f"`t={t:.2f}h` **[{label}]** {detail}")
        else:
            st.info("No significant events.")

    # ══════════════════════════════════════════════════════════════
    # MODULE DETAIL PANELS
    # ══════════════════════════════════════════════════════════════

    st.divider()
    st.subheader("Module Details")

    for mod_name in ["cellular", "immune", "vascular", "lymphatic",
                     "molecular", "epigenetic", "circadian", "morphogen", "spatial"]:
        mod_state = final.get(mod_name, {})
        if not mod_state:
            continue
        with st.expander(f"**{mod_name.title()}** Module"):
            cols = st.columns(min(len(mod_state), 4))
            for i, (k, v) in enumerate(mod_state.items()):
                if isinstance(v, (dict, list)):
                    continue
                with cols[i % len(cols)]:
                    if isinstance(v, float):
                        st.metric(k.replace("_", " ").title(), f"{v:.4f}")
                    else:
                        st.metric(k.replace("_", " ").title(), str(v))

    # ══════════════════════════════════════════════════════════════
    # EXPORT
    # ══════════════════════════════════════════════════════════════

    st.divider()
    st.subheader("Export Results")

    ex1, ex2 = st.columns(2)
    import json, io

    with ex1:
        summary = {
            "scenario": sim_scenario,
            "duration_hours": time_arr[-1] if time_arr else 0,
            "final_cancer": ts["n_cancer"][-1],
            "final_normal": ts["n_normal"][-1],
            "total_kills": ts["total_kills"][-1],
            "total_metastases": ts["total_metastases"][-1],
            "total_events": len(events),
            "event_summary": event_summary,
            # The death breakdown travels with the export, not just the
            # page: a number someone quotes from a downloaded file has to
            # be able to say what mechanism produced it. Divisions sit
            # beside it because a cycle-acting drug shows up there and
            # not in the deaths at all.
            "total_divisions": _total_divisions,
            "deaths_by_cause": dict(st.session_state.get(
                "sim_deaths_by_cause") or {}),
            "cancer_deaths_by_cause": dict(st.session_state.get(
                "sim_deaths_cancer") or {}),
            "departures_by_destination": dict(st.session_state.get(
                "sim_departures") or {}),
        }
        st.download_button("Download Summary (JSON)",
                           json.dumps(summary, indent=2, default=str),
                           "sim_summary.json", "application/json",
                           use_container_width=True)

    with ex2:
        buf = io.StringIO()
        keys = list(ts.keys())
        buf.write(",".join(keys) + "\n")
        n_rows = len(ts[keys[0]])
        for i in range(n_rows):
            row = ",".join(str(ts[k][i]) for k in keys)
            buf.write(row + "\n")
        st.download_button("Download Time Series (CSV)", buf.getvalue(),
                           "sim_timeseries.csv", "text/csv",
                           use_container_width=True)

    # The whole run as one scrubbable USD stage: every snapshot is a
    # frame, every recorded event is drawn on the frame it happened.
    runner_obj = st.session_state.get("sim_runner")
    if runner_obj is not None and getattr(runner_obj, "cell_snapshots", None):
        if st.button("Build USD timeline (.usdc)", use_container_width=True,
                     help="Cells where they were on each frame; kills, divisions, "
                          "deaths and recruitment on the frame they happened. "
                          "Scrub time in usdview or Omniverse."):
            import os
            import tempfile
            from cognisom.visualization.run_usd import write_run
            with tempfile.TemporaryDirectory() as td:
                out = os.path.join(td, "cognisom_run.usdc")
                try:
                    rep = write_run(out, runner_obj)
                    with open(out, "rb") as fh:
                        st.session_state["sim_usd_bytes"] = fh.read()
                    st.session_state["sim_usd_report"] = rep.describe()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"USD timeline not written: {exc}")
        if st.session_state.get("sim_usd_bytes"):
            st.caption(st.session_state.get("sim_usd_report", ""))
            st.download_button("Download USD timeline (.usdc)",
                               st.session_state["sim_usd_bytes"],
                               "cognisom_run.usdc", "application/octet-stream",
                               use_container_width=True)

else:
    st.info(
        "Configure scenario and parameters in the sidebar, then click "
        "**Run Simulation** to start the real 9-module engine."
    )

    # Show scenario descriptions
    st.subheader("Available Scenarios")
    for name, cfg in SCENARIOS.items():
        with st.expander(f"**{name}**"):
            st.markdown(cfg["desc"])
            for mod, params in cfg.items():
                if mod == "desc":
                    continue
                st.markdown(f"**{mod}**: `{params}`")

# Footer
from cognisom.dashboard.footer import render_footer
render_footer()
