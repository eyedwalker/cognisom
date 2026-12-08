"""The pMHC viewer must say whose peptide is in the groove.

THE DEFECT THESE TESTS WERE WRITTEN FOR. ``TargetStructureBuilder``
fetches a crystal structure for the patient's HLA allele and returns the
deposited file UNCHANGED -- its own docstring says "return as-is with
annotation". Nothing in this repository threads a 9-mer into a groove.
Three dashboard pages nonetheless styled the structure's peptide chain,
captioned it "Neoantigen peptide", put a red sphere on residue
``mutation_position_in_peptide + 1`` of it, and printed the patient's
peptide in a metric alongside. For the prostate demo that drew HTLV-1
Tax atoms, labelled as the patient's neoantigen, with a mutation marker
on a Tax residue.

AND THE TABLE IT READ FROM WAS NOT READ OFF ANYTHING. Audited against
the deposited files on 2026-12-08, nine of thirteen entries disagreed
with the structure they named: eight recorded a peptide the file does
not contain, two named a chain that is not the peptide, two were the
wrong allele outright, and eleven of thirteen resolutions were wrong.
A fabricated table is worse than an empty one, because the viewer
believed it.

So two things are pinned here. That the values in ``HLA_TEMPLATES``
come from the files -- re-checked against the live entries by the
``network`` tests at the bottom -- and that no caller can caption a
template's peptide as the patient's, because the structure now carries
``peptide_is_modelled`` and every page goes through one viewer.
"""
from __future__ import annotations

import pathlib
import re

import pytest

from cognisom.genomics.target_structure import (
    HLA_TEMPLATES,
    TEMPLATES_WITHDRAWN,
    PeptideMHCStructure,
    TargetStructureBuilder,
)
from cognisom.visualization import pmhc_viewer

REPO = pathlib.Path(__file__).resolve().parent.parent
PAGES = REPO / "cognisom" / "dashboard" / "_pages"
AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")

#: The demo patient's strongest binder, and the peptide 1HHK actually holds.
NEO_PEPTIDE = "YLVSCKITV"
TAX_PEPTIDE = "LLFGYPVYV"


class _Neo:
    """The shape ``build`` reads off a Neoantigen."""

    def __init__(self, allele="HLA-A*02:01", peptide=NEO_PEPTIDE):
        self.peptide = peptide
        self.wild_type_peptide = "YLVSCKITA"
        self.best_hla_allele = allele
        self.binding_affinity_nm = 12.1
        self.mutation_position_in_peptide = 8
        self.source_gene = "FBXL17"
        self.mutation = "D606V"
        self.all_allele_scores = {allele: 12.1}


@pytest.fixture
def offline_builder(tmp_path):
    """A builder whose cache already holds a stand-in for 1HHK.

    ``_fetch_template`` reads the cache before the network, so this
    exercises the template path without reaching RCSB.
    """
    (tmp_path / "1HHK.pdb").write_text(
        "HEADER    TEST\n" + "REMARK   1 STAND-IN FOR 1HHK\n" * 10 + "END\n")
    return TargetStructureBuilder(cache_dir=tmp_path)


# ── the table says what the files say ───────────────────────────────


def test_every_template_entry_is_completely_specified():
    assert HLA_TEMPLATES, "the table is empty"
    for allele, info in HLA_TEMPLATES.items():
        for key in ("pdb_id", "mhc_chain", "b2m_chain", "peptide_chain",
                    "allele_in_file", "resolution", "peptide", "description"):
            assert key in info, f"{allele} lacks {key}"
        assert re.fullmatch(r"[0-9][A-Z0-9]{3}", info["pdb_id"]), info["pdb_id"]
        for key in ("mhc_chain", "b2m_chain", "peptide_chain"):
            assert re.fullmatch(r"[A-Z]", info[key]), (allele, key, info[key])
        assert 0.5 < float(info["resolution"]) < 5.0, allele
        assert info["description"], allele


def test_every_recorded_peptide_could_be_one():
    """A class-I ligand, not a protein chain.

    The entry that recorded a 284-residue heavy chain as the peptide
    passed every other check in this file.
    """
    for allele, info in HLA_TEMPLATES.items():
        peptide = info["peptide"]
        assert 8 <= len(peptide) <= 11, (
            f"{allele}: {peptide!r} is {len(peptide)} residues, which is not "
            f"a class-I ligand -- is this a whole chain?")
        assert set(peptide) <= AMINO_ACIDS, (allele, peptide)


def test_the_withdrawn_alleles_are_withdrawn_and_say_why():
    """Deleted, not re-keyed to a near neighbour.

    3I6G is an A*02:01 structure and 1A1M is B*53:01; both were keyed to
    other alleles. A near neighbour is not the allele, and "no template"
    is an answer the builder already knows how to give.
    """
    for allele, reason in TEMPLATES_WITHDRAWN.items():
        assert allele not in HLA_TEMPLATES, f"{allele} came back"
        assert re.search(r"[0-9][A-Z0-9]{3}", reason), (
            f"{allele}: the reason must name the entry that was claimed")


def test_no_two_alleles_share_a_structure():
    """Two alleles pointing at one file means at least one is wrong.

    C*07:01 and C*07:02 both pointed at 5VGE, which is C*07:02.
    """
    seen = {}
    for allele, info in HLA_TEMPLATES.items():
        other = seen.setdefault(info["pdb_id"], allele)
        assert other == allele, (
            f"{allele} and {other} both claim {info['pdb_id']}")


# ── the structure carries what its coordinates hold ─────────────────


def test_a_template_does_not_claim_to_be_the_neoantigen(offline_builder):
    structure = offline_builder.build(_Neo())
    assert structure.method == "rcsb_template"
    assert structure.peptide == NEO_PEPTIDE          # what was asked for
    assert structure.coordinates_peptide == TAX_PEPTIDE   # what is drawn
    assert structure.peptide_is_modelled is False
    assert structure.shows_a_different_peptide is True


def test_a_template_carries_the_chain_ids_the_file_uses(offline_builder):
    structure = offline_builder.build(_Neo())
    info = HLA_TEMPLATES["HLA-A*02:01"]
    assert structure.peptide_chain_id == info["peptide_chain"]
    assert structure.mhc_chain_ids == [info["mhc_chain"], info["b2m_chain"]]


def test_the_peptide_only_fallback_is_the_right_molecule(tmp_path):
    """No template, no NIM: an extended chain of THIS peptide.

    Crude, but it is the peptide asked for, which the template is not --
    so this one may be named on screen.
    """
    builder = TargetStructureBuilder(cache_dir=tmp_path)
    structure = builder.build(_Neo(allele="HLA-Z*99:99"))
    assert structure.method == "peptide_only"
    assert structure.coordinates_peptide == NEO_PEPTIDE
    assert structure.peptide_is_modelled is True
    assert structure.shows_a_different_peptide is False


def test_an_unmodelled_structure_defaults_to_not_modelled():
    """The default must be the cautious one: a caller that forgets to
    set the flag understates what it has rather than overstating it."""
    assert PeptideMHCStructure(pdb_text="", method="x").peptide_is_modelled \
        is False


# ── the viewer says which it is ─────────────────────────────────────


def _template_structure():
    return PeptideMHCStructure(
        pdb_text="ATOM      1  CA  LEU C   1       0.0   0.0   0.0\nEND\n",
        method="rcsb_template", template_pdb_id="1HHK",
        hla_allele="HLA-A*02:01", peptide=NEO_PEPTIDE,
        coordinates_peptide=TAX_PEPTIDE, peptide_is_modelled=False,
        mutation_residue_index=8, mhc_chain_ids=["A", "B"],
        peptide_chain_id="C", confidence=2.50, source_gene="FBXL17",
        mutation="D606V")


def _predicted_structure():
    s = _template_structure()
    s.method = "alphafold2_multimer"
    s.template_pdb_id = None
    s.coordinates_peptide = NEO_PEPTIDE
    s.peptide_is_modelled = True
    s.confidence = 82.0
    return s


def test_a_template_gets_a_warning_that_names_the_other_peptide():
    level, text = pmhc_viewer.banner(_template_structure())
    assert level == "warning"
    assert TAX_PEPTIDE in text, text
    assert "NOT" in text and NEO_PEPTIDE in text
    assert "not modelled" in text


def test_a_prediction_is_allowed_to_say_it_is_the_peptide():
    level, text = pmhc_viewer.banner(_predicted_structure())
    assert level == "info"
    assert NEO_PEPTIDE in text
    assert TAX_PEPTIDE not in text


def test_the_caption_never_calls_a_template_peptide_the_neoantigen():
    caption = pmhc_viewer.caption(_template_structure())
    assert TAX_PEPTIDE in caption
    assert "not the neoantigen" in caption
    assert "mutation site" not in caption, (
        "a mutation cannot be marked on a peptide that does not carry it")
    assert pmhc_viewer.caption(_predicted_structure()).count("neoantigen") == 1


# ── the caption names only the chains the file has ───────────────────
#
# ``_build_peptide_only`` returns ``mhc_chain_ids=[]`` -- there is no MHC
# in that file at all. The caption used to fall back to "A" and "B"
# whenever the list was empty, so it announced an MHC-I heavy chain and a
# β2-microglobulin directly beneath a banner reading "extended peptide
# chain, no MHC". Same defect as the one this module exists to remove,
# one line further down the page.

def _peptide_only_structure():
    s = _predicted_structure()
    s.method = "peptide_only"
    s.confidence = None
    s.mhc_chain_ids = []
    return s


def test_the_caption_does_not_name_an_mhc_the_file_does_not_contain():
    caption = pmhc_viewer.caption(_peptide_only_structure())
    assert "heavy chain" not in caption, caption
    assert "microglobulin" not in caption, caption
    assert "no MHC in this file" in caption, caption
    assert NEO_PEPTIDE in caption, "the peptide it DOES have must be named"


def test_the_caption_still_names_both_chains_when_they_are_there():
    caption = pmhc_viewer.caption(_template_structure())
    assert "Chain A (grey surface): MHC-I heavy chain" in caption
    assert "Chain B (purple ribbon): β2-microglobulin" in caption
    assert "no MHC in this file" not in caption


def test_a_structure_with_a_heavy_chain_but_no_b2m_names_only_the_heavy():
    s = _template_structure()
    s.mhc_chain_ids = ["A"]
    caption = pmhc_viewer.caption(s)
    assert "MHC-I heavy chain" in caption
    assert "microglobulin" not in caption, (
        "β2m was named from a one-element chain list")


def test_the_viewer_styles_no_chain_the_structure_does_not_declare():
    html = pmhc_viewer.viewer_html(_peptide_only_structure())
    assert "addSurface" not in html, (
        "a surface was drawn for an MHC that is not in the file")
    assert "0x6366f1" not in html, "a β2m ribbon was styled with no β2m"
    assert 'chain: "C"' in html, "the peptide itself must still be drawn"


def test_the_viewer_still_styles_both_chains_when_they_are_there():
    html = pmhc_viewer.viewer_html(_template_structure())
    assert "addSurface" in html
    assert '{chain: "A"}' in html and '{chain: "B"}' in html


def test_no_mutation_marker_is_drawn_on_a_peptide_that_lacks_the_mutation():
    """The sharpest end of the defect: a red sphere and a gene label
    were placed on residue 9 of whatever peptide the crystal held."""
    html = pmhc_viewer.viewer_html(_template_structure())
    assert "0xff4444" not in html, "mutation marker drawn on a template"
    assert "addLabel" not in html
    marked = pmhc_viewer.viewer_html(_predicted_structure())
    assert "0xff4444" in marked and "FBXL17 D606V" in marked
    assert "resi: 9" in marked


def test_the_viewer_styles_the_chains_the_structure_names():
    """4NQX's peptide is chains M-R, not C. The old viewer styled chain
    C and then dimmed every letter from D to Z, which erased the peptide
    outright on the one template where that mattered."""
    s = _template_structure()
    s.peptide_chain_id = "M"
    html = pmhc_viewer.viewer_html(s)
    assert 'chain: "M"' in html
    assert "DEFGHIJKLMNOPQRSTUVWXYZ" not in html, (
        "a hardcoded dim list can swallow the peptide chain")
    # the peptide is styled AFTER the blanket recede, so it survives it
    assert html.index("viewer.setStyle({}, ") < html.index('chain: "M"')


def test_the_pdb_text_is_escaped_for_the_template_literal():
    s = _template_structure()
    s.pdb_text = "REMARK ` $ \\ end"
    html = pmhc_viewer.viewer_html(s)
    assert "\\`" in html and "\\$" in html


# ── no page builds its own ──────────────────────────────────────────


def _pages_that_build_a_structure():
    return [p for p in sorted(PAGES.glob("*.py"))
            if "TargetStructureBuilder" in p.read_text()]


def test_some_page_still_shows_a_structure():
    assert _pages_that_build_a_structure(), (
        "this guard is vacuous if no page builds one")


@pytest.mark.parametrize(
    "page", _pages_that_build_a_structure(),
    ids=lambda p: p.name)
def test_a_page_that_builds_a_structure_renders_it_through_the_one_viewer(page):
    """Three copies of a claim is three places for it to be wrong, and
    all three were. The claim is made once, in pmhc_viewer."""
    text = page.read_text()
    assert "pmhc_viewer" in text, (
        f"{page.name} builds a pMHC structure but not through pmhc_viewer")
    assert "3Dmol.org" not in text, (
        f"{page.name} still embeds its own viewer; it can drift from the "
        f"one that knows whose peptide it is drawing")


# ── the live entries still say what the table says ──────────────────
#
# `network`: skipped unless --run-network (tests/conftest.py). A
# transport error is RCSB having a bad day and says nothing about the
# stored values, so it skips; a disagreement is a finding and fails.

PDB_HOST = "files.rcsb.org"
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M"}


def _fetch_or_skip(pdb_id: str) -> str:
    """The entry's own text, or a skip that names what went wrong.

    ``requests`` rather than ``urllib``, which is what the builder uses,
    for one reason worth stating: urllib trusts the system certificate
    store and this repository's other live checks go through requests,
    which carries certifi. On a machine whose store is incomplete urllib
    raises a verification error that LOOKS exactly like the host being
    down, and a guard that cannot tell those apart reports the wrong
    party. A failure on our side still skips -- it says nothing about
    the stored values -- but it says whose failure it was.
    """
    import requests

    url = f"https://{PDB_HOST}/download/{pdb_id}.pdb"
    try:
        response = requests.get(url, timeout=30,
                                headers={"User-Agent": "python-requests"})
    except requests.exceptions.SSLError as exc:
        pytest.skip(f"TLS to {PDB_HOST} failed HERE, not at the host "
                    f"({type(exc).__name__}); the stored values are "
                    f"unverified by this run, not contradicted by it")
    except (requests.exceptions.ConnectionError,
            requests.exceptions.Timeout) as exc:
        pytest.skip(f"{PDB_HOST} unreachable ({type(exc).__name__}): the "
                    f"stored values are unverified by this run, not "
                    f"contradicted by it")
    if response.status_code >= 500 or response.status_code == 429:
        pytest.skip(f"{PDB_HOST} returned {response.status_code} for "
                    f"{pdb_id}: the host is having a bad day, which says "
                    f"nothing about the stored values")
    assert response.status_code == 200, (
        f"{PDB_HOST} returned {response.status_code} for {pdb_id}, which "
        f"this table cites. The entry has been withdrawn or replaced.")
    return response.text


def _chain_sequence(text: str, chain: str) -> str:
    residues = []
    for line in text.splitlines():
        if line.startswith("SEQRES") and line[11] == chain:
            residues.extend(line[19:].split())
    return "".join(THREE_TO_ONE.get(r, "X") for r in residues)


@pytest.mark.network
@pytest.mark.parametrize("allele", sorted(HLA_TEMPLATES), ids=str)
def test_the_deposited_entry_holds_the_peptide_the_table_records(allele):
    info = HLA_TEMPLATES[allele]
    text = _fetch_or_skip(info["pdb_id"])
    got = _chain_sequence(text, info["peptide_chain"])
    assert got == info["peptide"], (
        f"{allele}: the table records {info['peptide']!r} on chain "
        f"{info['peptide_chain']} of {info['pdb_id']}, and the deposited "
        f"file has {got!r} there. The viewer would draw {got!r} while "
        f"naming the patient's peptide.")


@pytest.mark.network
@pytest.mark.parametrize("allele", sorted(HLA_TEMPLATES), ids=str)
def test_the_deposited_entry_is_the_allele_it_is_keyed_to(allele):
    """The failure that hides best: a real structure of the wrong allele.

    Checked against the spelling the entry itself uses, recorded in the
    table, because depositors write HLA-B0702 as readily as HLA-B*07:02.
    """
    info = HLA_TEMPLATES[allele]
    text = _fetch_or_skip(info["pdb_id"])
    spelling = info["allele_in_file"]
    assert spelling in text, (
        f"{allele}: {info['pdb_id']} no longer names itself {spelling!r}. "
        f"Re-read the entry before trusting this key.")


@pytest.mark.network
@pytest.mark.parametrize("allele", sorted(HLA_TEMPLATES), ids=str)
def test_the_recorded_resolution_is_the_deposited_one(allele):
    info = HLA_TEMPLATES[allele]
    text = _fetch_or_skip(info["pdb_id"])
    found = None
    for line in text.splitlines():
        if line.startswith("REMARK   2 RESOLUTION"):
            match = re.search(r"([\d.]+)\s+ANGSTROM", line)
            if match:
                found = float(match.group(1))
                break
    assert found is not None, f"{info['pdb_id']} states no resolution"
    assert abs(found - float(info["resolution"])) < 0.005, (
        f"{allele}: table says {info['resolution']} A, {info['pdb_id']} "
        f"says {found} A")
