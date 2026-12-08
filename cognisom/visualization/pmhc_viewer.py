"""One peptide-MHC viewer, which says whose peptide it is drawing.

WHY THIS MODULE EXISTS. Three dashboard pages each built their own
3Dmol.js block for a :class:`PeptideMHCStructure`, and all three made
the same mistake independently: they styled the peptide chain, captioned
it "Neoantigen peptide", put a red sphere on residue
``mutation_position_in_peptide + 1`` of it, and printed the patient's
peptide sequence alongside in a metric. The builder's template path
returns the deposited crystal file UNCHANGED -- its own docstring says
"return as-is with annotation" -- so for the demo patient that drew
HTLV-1 Tax atoms, labelled as their neoantigen, with a mutation marker
on a Tax residue. Nothing in this repository folds a 9-mer into a
groove; see ``target_structure.PeptideMHCStructure.peptide_is_modelled``.

Three copies of a claim is three places for it to be wrong, so the
claim is made once, here, and it is made from the structure rather than
from the neoantigen that was asked about:

* ``peptide_is_modelled`` -- the coordinates are of the peptide asked
  for (an AlphaFold2-Multimer prediction, or the extended-chain
  fallback). Name it, mark the mutation.
* otherwise -- the coordinates are a template's. Name the template's
  OWN peptide, draw no mutation marker, and say plainly that the
  neoantigen's fold is not modelled.

The chain ids come off the structure too. They used to be hardcoded A /
B / C with every other chain dimmed, which hid the peptide outright on
the one template whose peptide chain is not C (4NQX: six copies on
chains M-R).
"""
from __future__ import annotations

from typing import Any, Tuple

#: Pulled in by the embedded page, as the dashboard already does.
VIEWER_SCRIPT = "https://3Dmol.org/build/3Dmol-min.js"

_BACKGROUND = "0x0a0a2e"


def _escape(pdb_text: str) -> str:
    """Make PDB text safe inside a JavaScript template literal."""
    return (pdb_text.replace("\\", "\\\\")
            .replace("`", "\\`")
            .replace("$", "\\$"))


def source_label(structure: Any) -> str:
    """One line naming where the coordinates came from."""
    method = getattr(structure, "method", "")
    confidence = getattr(structure, "confidence", None)
    if method == "rcsb_template":
        pdb_id = getattr(structure, "template_pdb_id", "?")
        res = f", {confidence:.2f} Å" if confidence else ""
        return f"RCSB PDB template {pdb_id}{res}"
    if method == "alphafold2_multimer":
        plddt = f" (pLDDT {confidence:.0f})" if confidence else ""
        return f"AlphaFold2-Multimer prediction{plddt}"
    if method == "peptide_only":
        return "extended peptide chain, no MHC"
    return method or "unknown source"


def banner(structure: Any) -> Tuple[str, str]:
    """``(level, text)`` for the notice above the viewer.

    ``level`` is "warning" exactly when the atoms on screen belong to a
    peptide other than the one the user asked about, because that is the
    case a reader must not miss.
    """
    source = source_label(structure)
    if getattr(structure, "peptide_is_modelled", False):
        return "info", (
            f"Structure source: **{source}** — these coordinates are of "
            f"`{structure.peptide}` itself."
        )
    other = getattr(structure, "coordinates_peptide", "") or "another peptide"
    return "warning", (
        f"Structure source: **{source}**, served unchanged. The peptide "
        f"in this groove is **`{other}`**, the one the structure was "
        f"solved with — NOT `{getattr(structure, 'peptide', '')}`. It "
        f"shows the binding groove of "
        f"{getattr(structure, 'hla_allele', 'this allele')}; the "
        f"neoantigen's own fold is not modelled."
    )


def caption(structure: Any) -> str:
    """The line under the viewer, naming each chain for what it is.

    Only chains the file actually contains are named. The peptide-only
    fallback sets ``mhc_chain_ids=[]`` -- there is no MHC in it at all --
    and this used to fall back to "A" and "B" anyway, so the caption
    announced an MHC-I heavy chain and a β2-microglobulin directly under
    a banner reading "extended peptide chain, no MHC". That is the same
    defect this module was written to remove, one line lower down.
    """
    chains = list(getattr(structure, "mhc_chain_ids", []) or [])
    pep = getattr(structure, "peptide_chain_id", "C")
    if getattr(structure, "peptide_is_modelled", False):
        mutation = getattr(structure, "mutation", "")
        marker = (f" | Red sphere: mutation site ({mutation})"
                  if mutation and getattr(structure, "mutation_residue_index",
                                          -1) >= 0 else "")
        pep_label = f"{getattr(structure, 'peptide', '')} (the neoantigen)"
    else:
        marker = ""
        pep_label = (f"{getattr(structure, 'coordinates_peptide', '')} — the "
                     f"template's own peptide, not the neoantigen")

    parts = []
    if chains:
        parts.append(f"Chain {chains[0]} (grey surface): MHC-I heavy chain")
    if len(chains) > 1:
        parts.append(f"Chain {chains[1]} (purple ribbon): β2-microglobulin")
    parts.append(f"Chain {pep} (coloured atoms): {pep_label}{marker}")
    if not chains:
        parts.append("no MHC in this file — the peptide alone")
    return " | ".join(parts)


def viewer_html(structure: Any, *, element_id: str = "pmhc-viewer",
                height: int = 550) -> str:
    """A self-contained 3Dmol.js block for ``structure``.

    The mutation marker is authored only when the coordinates are of the
    peptide the mutation is in. Everything else is styled from the
    structure's own chain ids, so a template whose peptide is not chain
    C still draws.
    """
    chains = list(getattr(structure, "mhc_chain_ids", []) or [])
    pep = getattr(structure, "peptide_chain_id", "C")
    pdb = _escape(getattr(structure, "pdb_text", ""))

    # Styled only where the chain exists. Styling a chain that is not in
    # the file is harmless to 3Dmol -- the selector matches nothing --
    # but it put a surface and a ribbon in the legend-bearing code for a
    # structure that is a bare peptide, which is how the caption came to
    # claim them too.
    mhc_styles = ""
    if chains:
        mhc_styles += f"""
        viewer.setStyle({{chain: "{chains[0]}"}},
                        {{cartoon: {{color: "0xcccccc", opacity: 0.6}}}});
        viewer.addSurface($3Dmol.SurfaceType.VDW,
                          {{opacity: 0.15, color: "0xdddddd"}},
                          {{chain: "{chains[0]}"}});"""
    if len(chains) > 1:
        mhc_styles += f"""
        viewer.setStyle({{chain: "{chains[1]}"}},
                        {{cartoon: {{color: "0x6366f1", opacity: 0.3}}}});"""

    marker = ""
    index = getattr(structure, "mutation_residue_index", -1)
    if getattr(structure, "peptide_is_modelled", False) and index >= 0:
        label = (f"{getattr(structure, 'source_gene', '')} "
                 f"{getattr(structure, 'mutation', '')}").strip()
        marker = f"""
                viewer.addStyle({{chain: "{pep}", resi: {index + 1}}},
                                {{sphere: {{radius: 0.8, color: "0xff4444"}}}});
                viewer.addLabel("{label}", {{
                    backgroundColor: "0xff4444", backgroundOpacity: 0.8,
                    fontColor: "white", fontSize: 14, showBackground: true
                }}, {{chain: "{pep}", resi: {index + 1}}});"""

    return f"""
    <script src="{VIEWER_SCRIPT}"></script>
    <div id="{element_id}" style="width: 100%; height: {height}px;
         border-radius: 12px; overflow: hidden;
         border: 1px solid rgba(128,128,128,0.2);
         background: #0a0a2e;"></div>
    <script>
    (function() {{
        var viewer = $3Dmol.createViewer("{element_id}",
                                         {{backgroundColor: "{_BACKGROUND}"}});
        viewer.addModel(`{pdb}`, "pdb");

        // Everything recedes first, so no chain is left in the default
        // style; the three named chains are then drawn over the top.
        // (Dimming by a hardcoded letter list used to erase the peptide
        // on the one template whose peptide chain is not C.)
        viewer.setStyle({{}}, {{cartoon: {{color: "0x444444", opacity: 0.12}}}});
{mhc_styles}
        viewer.setStyle({{chain: "{pep}"}}, {{
            stick: {{radius: 0.25, colorscheme: "Jmol"}},
            sphere: {{radius: 0.5, colorscheme: "Jmol"}}
        }});{marker}

        viewer.zoomTo({{chain: "{pep}"}}, 800);
        viewer.spin("y", 0.3);
        viewer.render();
    }})();
    </script>
    """
