"""Bio-USD: the standard, its code, and how to use it. No login.

Why the specification is not typed into this page
-------------------------------------------------
Bio-USD's normative text is generated from ``vocabulary.py``
(``render_spec_markdown``), the same module the writer and the validator
read. This page renders that function's output, so the specification a
visitor reads here cannot disagree with the code that checks files.

Why the example runs when the page loads
----------------------------------------
The first code block on this page is executed against the package this
deployment ships, and the validator's real verdict is printed under it.
If the example ever stops working, the page shows the failure instead of
a transcript of an old success.

Like the demo page it calls no gate, so it must stay read-only: the only
thing it writes is the example file, into a temporary directory that is
deleted at once.
"""

import json
import tempfile
from pathlib import Path

import streamlit as st

import cognisom.dashboard as _dashboard_pkg
from cognisom.biousd import standard as biousd
from cognisom.dashboard.page_config import safe_set_page_config

safe_set_page_config(page_title="Cognisom | Bio-USD",
                     page_icon="\U0001f9ec", layout="wide")

REPO = "https://github.com/eyedwalker/biousd"
CONCEPT_DOI = biousd.CONCEPT_DOI
VERSION_DOI = biousd.ARCHIVED_VERSION_DOI

# ``ARCHIVED_VERSION``, not ``VERSION``. This page publishes instructions
# a reader runs, and ``biousd.VERSION`` is the DRAFT in this tree: while
# it read ``@v{biousd.VERSION}`` the live page served
# ``pip install "git+...@v0.6.0"``, which cannot resolve, because v0.5.0
# is the newest tag on the mirror. The previous deploy's string worked;
# bumping the vocabulary to 0.6.0 broke it, on a public page, with every
# test green -- scripts/live_probe.py captures no ``st.code`` element, so
# nothing rendering-side can see an install line at all.
# tests/test_the_pages_do_not_publish_an_unreleased_version.py reads the
# source instead, which is where the string is decided.
INSTALL = f'pip install "git+{REPO}@v{biousd.ARCHIVED_VERSION}"'

_EXAMPLES = Path(biousd.__file__).resolve().parent / "examples"
# Resolved from the PACKAGE, not from __file__. A public page is run by
# app.py with exec(compile(...)), which does not rebind __file__ -- so
# inside this page __file__ is app.py, and parent.parent pointed at
# cognisom/ rather than cognisom/dashboard/. The directory simply did
# not exist, .exists() was False, and the whole section silently did not
# render in production while rendering perfectly under AppTest, which
# runs the page as a script. 44_roadmap.py resolves its videos this way
# for the same reason.
_ASSETS = Path(_dashboard_pkg.__file__).resolve().parent / "assets"


def _targets_caption(facts_path: Path) -> str:
    """The figure's provenance, read from the manifest beside it.

    Falls back to the part that does not depend on the run if the
    manifest is missing or unreadable: the figure is still true, and a
    caption that invented its numbers would be worse than one that
    leaves them out.
    """
    tail = ("Affinities are MHCflurry predictions on a real patient's "
            "variants. The subclonal fraction is a modelling choice, and "
            "the engine is right about how many cells carry the variant "
            "and not about which ones. Research use only.")
    try:
        facts = json.loads(facts_path.read_text())
        stages = {s["tag"]: s for s in facts["stages"]}
        strong, weak = stages["strong"], stages["weak"]
        cancer = facts["cancer"]
        return (
            f"{facts['cells']:,} cells, {cancer} of them cancer, from seed "
            f"{facts['seed']}. {strong['peptide']} at "
            f"{strong['ic50_nm']:.1f} nM reaches {strong['carriers']} of the "
            f"{cancer} cancer cells; {weak['peptide']} at "
            f"{weak['ic50_nm']:.1f} nM reaches all of them. {tail}"
        )
    except (OSError, ValueError, KeyError, TypeError):
        return tail


def _mechanism_caption(facts_path: Path) -> str:
    """The four cells the mechanism figure drew, from the manifest.

    Reads the ``cards`` block the render script records. Falls back to
    the claim that does not depend on the run, for the same reason
    _targets_caption does: a caption that invented its numbers would be
    worse than one that leaves them out.
    """
    tail = ("What a T cell for one peptide can see is `bio:cell:mhc1` "
            "times `bio:cell:peptideOccupancy`, so the two columns come "
            "as a pair. This is what the cell DISPLAYS, not whether it "
            "dies. Research use only.")
    try:
        cards = json.loads(facts_path.read_text())["cards"]
        same = [c for c in cards if c["kind"] == "cancer"]
        shown = ", ".join(
            f"{c['holding']}" for c in cards)
        return (
            f"Four real cells, left to right displaying {shown} "
            f"hundredths of a healthy cell's class I. The middle two are "
            f"one cell (#{same[0]['cell']}) under two peptides: same "
            f"surface, different loading. {tail}"
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return tail


# The exact code shown in the first example, executed below.
WRITE_EXAMPLE = '''\
import biousd

biousd.write_cells("scene.usdc", [
    {"position": (12.4, 8.1, 50.0), "cell_type": "cancer",
     "ontology_term": "NCIT:C2919", "scale_um": 12.0, "phase": "S"},
    {"position": (31.0, 9.7, 50.0), "cell_type": "immune",
     "ontology_term": "CL:0000625", "scale_um": 8.0},
])

table = biousd.read_cells("scene.usdc")
print(table.n, table["bio:cell:ontologyTerm"])
'''

MINIMAL_USDA = '''\
#usda 1.0
(
    customLayerData = { string "bio:version" = "@VERSION@" }
    defaultPrim = "Cells"
    metersPerUnit = 1e-06
    upAxis = "Y"
)
def PointInstancer "Cells" (
    prepend apiSchemas = ["BioCellAPI"]            # optional, new in 0.2.0
)
{
    def Sphere "Prototype"                         # unit diameter: the instance scale is the cell's
    {
        double radius = 0.5
    }
    rel prototypes = </Cells/Prototype>
    point3f[] positions = [(12.4, 8.1, 50.0), (31.0, 9.7, 50.0)]
    int[] protoIndices = [0, 0]
    float3[] scales = [(12, 12, 12), (8, 8, 8)]
    int[] primvars:bio:cell:id = [0, 1] (interpolation = "varying")
    token[] primvars:bio:cell:type = ["cancer", "immune"] (interpolation = "varying")
    token[] primvars:bio:cell:ontologyTerm = ["NCIT:C2919", "CL:0000625"] (interpolation = "varying")
}
'''

PLAIN_USD_EXAMPLE = '''\
from pxr import Usd, UsdGeom          # OpenUSD only; no Bio-USD code

stage = Usd.Stage.Open("scene.usdc")
for prim in stage.Traverse():
    if prim.IsA(UsdGeom.PointInstancer):
        cells = UsdGeom.PointInstancer(prim)
        primvars = UsdGeom.PrimvarsAPI(prim)
        print(primvars.GetPrimvar("bio:cell:type").Get())
        print(primvars.GetPrimvar("bio:cell:ontologyTerm").Get())
        print(cells.GetPositionsAttr().Get())       # micrometres
        print(cells.GetScalesAttr().Get())          # diameters, micrometres
'''

COGNISOM_EXAMPLE = '''\
from cognisom.dashboard.engine_runner import EngineRunner
from cognisom.visualization.run_usd import write_run

runner = EngineRunner(scenario="Baseline", duration=2.0)
runner.build()
runner.run()

# One PointInstancer, time-sampled: positions, sizes, lineage, cell-cycle
# phase and viability for every cell at every recorded frame.
write_run("run.usdc", runner)
'''


@st.cache_data(show_spinner=False)
def _run_the_example(code: str, version: str):
    """Execute the first example and validate what it wrote.

    ``version`` is part of the cache key so a new package version re-runs.
    Returns (printed line, validator verdict, error or None).
    """
    import contextlib
    import io
    import os

    out = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp:
        cwd = os.getcwd()
        try:
            os.chdir(tmp)
            # The example says `import biousd`. Inside Cognisom the package
            # is cognisom.biousd.standard, so the namespace is handed it
            # under that name and the one import line is dropped -- rather
            # than aliasing it in sys.modules, which would change what
            # every later `import biousd` in this server process gets.
            assert code.startswith("import biousd\n"), code[:40]
            body = code[len("import biousd\n"):]
            namespace = {"__name__": "__biousd_example__", "biousd": biousd}
            with contextlib.redirect_stdout(out):
                exec(compile(body, "<example>", "exec"), namespace)
            report = biousd.validate("scene.usdc")
            return out.getvalue().strip(), report.describe().replace(
                tmp + os.sep, ""), None
        except Exception as exc:                            # noqa: BLE001
            return out.getvalue().strip(), "", f"{type(exc).__name__}: {exc}"
        finally:
            os.chdir(cwd)


# ── Header ───────────────────────────────────────────────────────────

st.title("Bio-USD")
st.markdown(
    f"**Biological cells on OpenUSD, as a convention anyone can write to.** "
    f"Draft {biousd.VERSION} · Apache 2.0 · "
    f"[source]({REPO}) · DOI [{CONCEPT_DOI}](https://doi.org/{CONCEPT_DOI})"
)
st.markdown(
    "A Bio-USD file is an ordinary OpenUSD stage. Cells are instances of a "
    "`PointInstancer`, and what each cell *is* rides along as per-cell "
    "primvars. It adds no prim types, so every OpenUSD tool already opens "
    "it — usdview, NVIDIA Omniverse and Isaac Sim, Houdini, Blender. And "
    "because each cell can carry a **Cell Ontology** term, a scene can be "
    "joined to CZ CELLxGENE, the Human Cell Atlas and Tabula Sapiens, which "
    "annotate their cells with the same identifiers."
)
# The release numbers below are TYPED, not interpolated from
# biousd.VERSION: "since 0.4.0 a stage can carry vessels" is a fact
# about a release and stays true, whereas f"since {VERSION}" silently
# re-attributed vessels and fields to 0.5.0 the moment the version
# moved. Counts are still derived -- those do change.
st.markdown(
    "Since **0.4.0** a stage can also carry the cells' *environment*: "
    "**blood vessels** as `BasisCurves` whose width is the lumen "
    "diameter, and **sampled fields** — oxygen, glucose, lactate and "
    "the rest — as a grid of values with an explicit unit. Both are "
    "optional, and both state their units in the file rather than by "
    "convention, so a reader never has to guess whether a number is mmHg "
    "or a fraction."
)
st.markdown(
    "**0.5.0** adds the pair a T cell actually reads: the **peptide** a "
    "cell is displaying and the **share of its MHC class I** carrying "
    "that peptide. They multiply with the surface class I level, so a "
    "cell can be invisible either by shedding class I or by loading "
    "little of that one peptide onto what remains — different biology, "
    "and one number could not tell them apart. An empty peptide token "
    "is a measurement, not a gap: a cell without the variant cannot "
    "display the neoantigen."
)
# The key count and the one token we added are derived; the release
# number is typed, on the same rule as the paragraphs above.
_n_sample = len(biousd.vocabulary.SAMPLE_KEYS)
_ours = sorted(set(biousd.vocabulary.TISSUE_TYPES)
               - set(biousd.vocabulary.CZI_TISSUE_TYPES))
st.markdown(
    f"**0.6.0** adds the other half of the question: not what is in the "
    f"file, but what it is a sample **of**. {_n_sample} optional keys "
    "name the organism, tissue, disease, developmental stage, assay and "
    "kind of sample, as ontology terms rather than free text — the "
    "required fields of the Chan Zuckerberg Initiative's "
    "[cross-modality schema]"
    "(https://github.com/chanzuckerberg/data-guidance/blob/main/standards/"
    "cross-modality/1.0.0/schema.md), in the same ontologies, so a stage "
    "is describable in the vocabulary their federated data service "
    "indexes on without a translation table. A file that knows none of "
    "this stays silent and stays conforming; a file that answers wrongly "
    "is refused at the writer."
)
st.markdown(
    f"One value is ours and not theirs: `{_ours[0]}`. That schema's "
    "closed set is `tissue`, `organoid` and `cell culture`, and a "
    "simulation is none of them — so a stage carrying ours is not "
    "submittable there until the term exists upstream. It is in the "
    "vocabulary anyway, because without it a predicted tissue cannot be "
    "told from a measured one, and that is the confusion this whole "
    "convention exists to prevent. Every scene Cognisom writes now says "
    f"`{_ours[0]}`, and no caller can overrule it."
)
st.caption(
    "It is the format Cognisom writes its simulations in: the ray-traced "
    "video on the [roadmap page](/?page=roadmap) was rendered from one."
)

st.divider()

# ── The whole idea ───────────────────────────────────────────────────

st.subheader("The whole idea, in one file")
# The counts and the version are read from the vocabulary rather than
# typed, because they moved twice (0.2 -> 0.3 added oxygen and MHC-I,
# 0.4 added vessels and fields) and a hand-written "five more" was
# already wrong by two when this line was last read.
_n_required = sum(1 for p in biousd.vocabulary.CELL_PRIMVARS if p.required)
_n_optional = len(biousd.vocabulary.CELL_PRIMVARS) - _n_required
st.markdown(
    f"**{_n_required}** primvars are required — an id and a coarse type. "
    f"**{_n_optional}** more are typed when present: ontology term, "
    "cell-cycle phase, age, viability, relative volume, oxygen tension, "
    "MHC-I surface level, and the displayed peptide with its occupancy. "
    "Positions and diameters are in micrometres. "
    "This block is a conforming file as it stands — the optional columns "
    "it leaves out are reported as warnings, not errors."
)
st.code(
    MINIMAL_USDA.replace("@VERSION@", biousd.VERSION), language="text"
)

# ── Install ──────────────────────────────────────────────────────────

st.subheader("Install")
st.code(INSTALL, language="bash")
st.caption(
    "Python 3.10 or later; it brings `usd-core` with it. Not yet on PyPI, "
    "so install from the tagged release on GitHub."
)
if biousd.ARCHIVED_VERSION != biousd.VERSION:
    st.caption(
        f"That installs **{biousd.ARCHIVED_VERSION}**, the newest released "
        f"and archived version, which is what the tag resolves to. The "
        f"vocabulary in this tree is a draft at **{biousd.VERSION}**: the "
        f"spec below and the example above are that draft, and it is not "
        f"released, not archived and not installable yet."
    )

# ── Write one, read one ──────────────────────────────────────────────

st.subheader("Write a file, read it back")
st.code(WRITE_EXAMPLE, language="python")

printed, verdict, error = _run_the_example(WRITE_EXAMPLE, biousd.VERSION)
if error:
    st.error(
        "This example failed when the page ran it, so it is shown failing "
        f"rather than as an old success: `{error}`"
    )
else:
    st.markdown("**Run on this server when the page loaded:**")
    st.code(f"{printed}\n\n$ biousd-validate scene.usdc\n{verdict}",
            language="text")

# ── Any OpenUSD reader ───────────────────────────────────────────────

st.subheader("Read it with plain OpenUSD")
st.markdown(
    "Nothing about the format needs Bio-USD's own code to read. This is "
    "OpenUSD's Python API alone:"
)
st.code(PLAIN_USD_EXAMPLE, language="python")

# ── Validate ─────────────────────────────────────────────────────────

st.subheader("Check a file")
# The verdict line is the one this server just produced for the example
# above, not a transcript typed into the page. It used to be hardcoded
# as "0 error(s), 0 warning(s)", which went stale the moment the
# vocabulary gained two optional primvars the example does not write --
# a public page asserting a validator result nobody ran.
_headline = verdict.splitlines()[0] if verdict else (
    "(the example above did not run on this server, so there is no "
    "real verdict to show here)"
)
st.code(
    f"$ biousd-validate scene.usdc\n{_headline}\n\n"
    "$ biousd-check scene.usdc      # OpenUSD's validation framework, then Bio-USD\n",
    language="bash",
)
st.markdown(
    "`biousd-validate` checks exactly what the specification says and "
    "nothing else. `biousd-check` runs OpenUSD's own validation framework "
    "first and gives one report. Both exit 0 (conforms), 1 (does not) or "
    "2 (could not be read), so they drop into CI. Every finding has a "
    "code, listed in the specification below."
)

# ── Ontology terms ───────────────────────────────────────────────────

st.subheader("Which ontology term?")
st.code(
    "from biousd.terms import curie_for\n\n"
    "curie_for(\"Macrophage M1\")   # 'CL:0000863'\n"
    "curie_for(\"Macrophage M2\")   # 'CL:0000890'\n"
    "curie_for(\"blancmange\")      # None -- an unknown name is not guessed\n",
    language="python",
)
st.markdown(
    "A starter map from 43 cell identities to Cell Ontology and NCI "
    "Thesaurus terms, every one resolved by **exact** label match. A fuzzy "
    "search returned four wrong tissues with full confidence, which is why "
    "that rule exists."
)

# ── From other tools ─────────────────────────────────────────────────

st.subheader("From PhysiCell")
st.code(
    f'pip install "biousd[physicell] @ git+{REPO}'
    f'@v{biousd.ARCHIVED_VERSION}"\n'
    "biousd-from-physicell output00000001.xml output00000001.usdc "
    "--type 0=normal --type 1=cancer",
    language="bash",
)
st.markdown(
    "A PhysiCell / MultiCellDS snapshot converts directly; cell-type names "
    "are not in PhysiCell's output, so you supply them. Bio-USD is meant to "
    "sit beside MultiCellDS, not replace it: the ontology term is the join "
    "between the two."
)

st.subheader("From a Cognisom simulation")
st.code(COGNISOM_EXAMPLE, language="python")

# ── What the peptide pair is for ─────────────────────────────────────
#
# A committed figure rather than a live render: drawing it needs the
# real MHCflurry predictor and a couple of minutes of engine time,
# neither of which belongs in a page load.
# scripts/render_target_figures.py draws it from a fixed seed and
# writes a manifest beside it recording the run, so the caption below
# is READ from that file rather than typed here -- a number typed
# under a committed picture goes stale the first time the picture is
# redrawn, and nothing fails when it does.
#
# The figure is drawn by reading the stage back out with
# biousd.read_cells, never from the live engine, because a picture of
# the engine's own arrays would not show that the FILE carries what a
# consumer needs.

_TARGETS_PNG = _ASSETS / "what_a_t_cell_sees.png"
_MECHANISM_PNG = _ASSETS / "why_a_cell_is_visible.png"
_TARGETS_FACTS = _ASSETS / "target_figures.json"

if _TARGETS_PNG.exists():
    st.subheader("What the peptide pair is for")
    st.markdown(
        "A stage carrying `bio:cell:peptide` and "
        "`bio:cell:peptideOccupancy`, drawn by reading those two "
        "columns back out of the file. What a T cell specific for one "
        "peptide can see is the two columns multiplied \u2014 "
        "`bio:cell:mhc1 \u00d7 bio:cell:peptideOccupancy` \u2014 so a "
        "cell can go dark two different ways: by shedding class I from "
        "its surface, or by loading little of *that* peptide onto the "
        "class I it keeps. One column alone cannot tell those two "
        "apart, which is why 0.5.0 adds a pair rather than a single "
        "number."
    )

    # Mechanism before consequence. The tissue figure below shows WHICH
    # cells a T cell can see; it cannot show why any one of them is
    # pale, and there are three different reasons with three different
    # meanings. This one decomposes the product on four single cells.
    if _MECHANISM_PNG.exists():
        st.image(str(_MECHANISM_PNG), use_container_width=True)
        st.caption(_mechanism_caption(_TARGETS_FACTS))

    st.markdown(
        "Across a whole tumour the same two columns decide which cells "
        "a given target reaches. One tumour, shown twice for two "
        "candidate targets from the same patient: a tight binder that "
        "only part of the tumour carries, and a weak binder that all of "
        "it carries."
    )
    st.image(str(_TARGETS_PNG), use_container_width=True)
    st.caption(_targets_caption(_TARGETS_FACTS))

# ── Examples to download ─────────────────────────────────────────────

st.subheader("Example files")
_FILES = (
    ("minimal_200_cells.usda", "200 cells, human-readable text"),
    ("tissue_slab_10k_cells.usdc", "a 10,000-cell tissue slab"),
    ("coloured_by_age_2k_cells.usdc", "2,000 cells coloured by a per-cell field"),
)
cols = st.columns(len(_FILES))
for col, (name, what) in zip(cols, _FILES):
    path = _EXAMPLES / name
    with col:
        if path.exists():
            st.download_button(
                f"{name}", data=path.read_bytes(), file_name=name,
                mime="application/octet-stream", use_container_width=True)
            st.caption(f"{what} · {path.stat().st_size / 1024:,.0f} KB")
st.caption("All three were written by the reference writer, apply the "
           "schema, and pass the validator. Open them in usdview, "
           "Omniverse or Blender.")

st.divider()

# ── The specification ────────────────────────────────────────────────

st.subheader(f"The specification, version {biousd.VERSION}")
st.caption(
    "Rendered from `vocabulary.py`, the module the writer and the validator "
    "read — so this text cannot disagree with the code that checks files."
)
with st.expander("Read the full specification", expanded=False):
    st.markdown(biousd.render_spec_markdown())

# ── Status ───────────────────────────────────────────────────────────

st.subheader("Status, honestly")
st.markdown(
    """
- **Draft.** One implementation writes it today: Cognisom. It becomes a
  standard when someone else writes to it, not before.
- **The ontology join is the point.** `bio:cell:type` exists for renderers
  that only want a label; `bio:cell:ontologyTerm` is what makes a file mean
  something outside the tool that wrote it.
- **Not a simulation format.** It says what cells are and where, not how
  they got there.
- **The schema is optional.** `BioCellAPI` is a codeless applied API schema
  that documents the primvars to tools that load it. A file is conforming
  with or without it, which is why the files open everywhere.
"""
)
st.markdown(
    f"**Feedback:** open an issue at [{REPO.removeprefix('https://')}]({REPO}), "
    "or write a file and run the validator on it. The questions worth "
    "answering first: is the required set right, is the coarse type list "
    "useful or a nuisance, and what is missing for your tool to read it?"
)
st.markdown(
    f"**Cite:** Bio-USD, DOI [{CONCEPT_DOI}](https://doi.org/{CONCEPT_DOI}) "
    f"(all versions) or [{VERSION_DOI}](https://doi.org/{VERSION_DOI}) "
    f"(version {biousd.ARCHIVED_VERSION}). Please cite the version you "
    "wrote to."
)
