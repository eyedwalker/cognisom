"""An HLA allele must not quietly become its gene.

The ESM Atlas UniProt resolver returns ``P04439`` -- HLA-A at gene level
-- when asked for ``P01892``, HLA-A*02:01. HTTP 200, generic sequence,
generic content hash, no warning. Since the class I peptide-binding
groove is exactly what differs between alleles, a pipeline resolving
alleles that way would fold the same groove for all 608 TESLA rows and
report a confident null that nothing downstream could detect.

So ``scripts/tesla_benchmark/resolve_alleles.py`` goes to IPD-IMGT/HLA
and the result is pinned in a committed manifest. These tests hold the
three properties that make the pin worth having:

* the thirteen chains are **distinct** -- the collapse, if it ever
  recurs, fails here rather than after the credits are spent;
* every chain's **P-group** matches the allele asked for, a P-group
  being defined as identical in the antigen-recognition domain;
* the construct boundary is the one the **pre-registration** names, so
  the analysis cannot drift from the document that fixed it.

Network tests re-fetch and SKIP on a transport error, because a
laboratory being unreachable is not a disagreement. A sequence that
comes back DIFFERENT from the manifest is a failure, loudly: it means
IMGT revised something a pre-registered analysis pinned.
"""
from __future__ import annotations

import csv
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
BENCH = REPO / "scripts" / "tesla_benchmark"
MANIFEST = BENCH / "alleles_manifest.tsv"
PREREG = BENCH / "PREREGISTRATION_STRUCTURE.md"
LABELS = BENCH / "labels.tsv"

sys.path.insert(0, str(BENCH))
import resolve_alleles as ra  # noqa: E402


@pytest.fixture(scope="module")
def manifest():
    return ra.read_manifest(MANIFEST)


# ── the pin itself ───────────────────────────────────────────────────


def test_the_manifest_covers_every_tesla_allele(manifest):
    assert set(manifest) == set(ra.TESLA_ALLELES)
    assert len(manifest) == 13


def test_every_chain_is_distinct(manifest):
    """The collapse this file exists to prevent, as an assertion.

    Thirteen alleles that hash to fewer than thirteen values means
    something resolved two of them to one sequence.
    """
    hashes = [r["construct_sha256"] for r in manifest.values()]
    assert len(set(hashes)) == 13, "two alleles share a construct chain"


def test_every_p_group_matches_the_allele_asked_for(manifest):
    """A P-group is identical in the antigen-recognition domain.

    It is therefore the check that resolution preserved the groove --
    not merely that it returned something from the right locus.
    """
    for two, row in sorted(manifest.items()):
        assert row["p_group"].startswith(two), (two, row["p_group"])


def test_a_gene_level_accession_is_not_what_we_resolved_to(manifest):
    """Guard against the specific failure, by name.

    ``P04439`` is the generic HLA-A entry the Atlas substitutes. Nothing
    in the manifest may cite it as the source of a *sequence*; it
    appears only as the UniProt entry the extracellular BOUNDARY came
    from, which is a conserved domain limit and not allele-specific.
    """
    for two, row in sorted(manifest.items()):
        assert row["imgt_accession"].startswith("HLA"), (two, row)
        assert row["imgt_accession"] != "P04439"


def test_the_reference_allele_is_not_assumed_to_end_in_01_01(manifest):
    """``B*27:05`` resolves to ``B*27:05:02:01``.

    Hardcoding ``:01:01`` would have produced a wrong sequence for that
    one allele and a right one for the other twelve -- the shape of bug
    that survives a spot check.
    """
    assert manifest["B*27:05"]["reference_allele"] == "B*27:05:02:01"
    odd = [t for t, r in manifest.items()
           if not r["reference_allele"].endswith(":01:01")]
    assert odd == ["B*27:05"], odd


# ── the construct matches the pre-registration ───────────────────────


def test_the_signal_peptide_length_is_one_value_from_two_sources(manifest):
    """IMGT annotates 24 per allele; UniProt says 1-24 for all three loci.

    Everything downstream is offset by this number, so it is checked
    rather than trusted to one source.
    """
    assert {r["signal_len"] for r in manifest.values()} == {24}


def test_the_construct_length_is_the_sourced_extracellular_domain(manifest):
    for two, row in sorted(manifest.items()):
        uniprot, expected = ra.EXTRACELLULAR[two[0]]
        assert row["construct_len"] == expected, (two, row["construct_len"])
        assert row["uniprot_boundary"] == uniprot, (two, row)


def test_the_construct_is_shorter_than_the_mature_chain(manifest):
    """Because the mature chain carries a transmembrane helix.

    If these were ever equal, the pipeline would be folding a membrane
    protein with no membrane.
    """
    for two, row in sorted(manifest.items()):
        assert row["construct_len"] < row["mature_len"], two
        assert row["mature_len"] == row["precursor_len"] - row["signal_len"], two


def test_the_preregistration_states_the_same_numbers(manifest):
    """The document fixed the construct before any fold existed.

    A boundary that drifted from it would make the pre-registration a
    description of something else.
    """
    text = PREREG.read_text()
    assert "release 3.66.0" in text
    for locus, (uniprot, length) in sorted(ra.EXTRACELLULAR.items()):
        assert uniprot in text, uniprot
        assert str(length) in text, (locus, length)
    assert "P01892" in text and "P04439" in text, \
        "the pre-registration must name the substitution it avoids"
    assert ra.B2M_ACCESSION in text


def test_the_preregistration_fixes_a_falsifiable_band():
    """A prediction with no number is not a prediction."""
    text = PREREG.read_text()
    assert "0.03" in text, "P1 has no band"
    assert "written 2026-12-10, BEFORE any complex has been folded" in text
    for marker in ("P1", "P2", "P3", "P4"):
        assert f"**{marker}" in text, marker


def test_the_amendment_is_dated_and_still_pre_data():
    """An amendment is only admissible before any number exists.

    The document must say so in its own heading, because a reader
    cannot otherwise tell a pre-data amendment from a post-hoc one --
    and that distinction is the whole value of the original.
    """
    text = PREREG.read_text()
    assert "## Amendment 1 -- 2026-12-10, still before any complex has been folded" in text
    assert "no fold has been run and no score has been seen" in text


def test_the_amendment_adds_a_band_and_not_an_arm(manifest):
    """P5 is falsifiable, and the three arms are still three.

    A fourth ranking arm would multiply the chance that one clears its
    band by luck. The amendment says so; this holds it to that.
    """
    text = PREREG.read_text()
    assert "**P5" in text, "the amendment added a prediction with no marker"
    assert "at or above 0.10" in text, "P5 has no band"
    assert "The three arms stay three" in text
    # No C3/C4 arm smuggled in beside the three the original fixed.
    for ghost in ("**C3", "**C4"):
        assert ghost not in text, f"{ghost} is a fourth arm"
    assert "pair_chains_iptm" in text, \
        "the amendment must name the field that prompted it"


def test_p3_was_not_retracted_to_make_room_for_p5():
    """The original prediction stands, or the amendment is a rescue.

    P3 said global ipTM is confounded. The new field does not make that
    false, and quietly dropping P3 would convert an amendment into a
    second guess at the same question.
    """
    text = PREREG.read_text()
    assert "P3 stands as written" in text
    assert "**P3.**" in text, "P3's original statement was removed"


def test_amendment_2_is_dated_and_still_pre_tesla_data():
    """The second amendment is only admissible before the 608 are folded.

    One complex HAS been folded by now, deliberately not one of the 608,
    so the heading has to make that distinction instead of claiming
    nothing was ever run.
    """
    text = PREREG.read_text()
    assert ("## Amendment 2 -- 2026-12-10, still before any TESLA complex "
            "has been folded") in text
    assert "GILGFVFTL" in text, \
        "the amendment must name the complex that WAS folded"
    assert "verified absent from `labels.tsv`" in text
    assert "No TESLA score exists." in text


def test_p5_names_one_iptm_entry_because_the_matrix_is_asymmetric():
    """A non-symmetric metric with an unnamed entry is two shots at one band.

    pair_chains_iptm[c1][c2] maxes over the rows of c2, so the
    peptide-to-heavy interface has two values. The document must say
    which one P5 is measured on, and must commit to reporting the other
    alongside it.
    """
    text = PREREG.read_text()
    assert "pair_chains_iptm` IS NOT SYMMETRIC" in text or \
           "is not symmetric" in text.lower(), "the asymmetry is not stated"
    assert "`pair_chains_iptm[A][C]`" in text, "P5's entry is not named"
    assert "[0][2]" in text, "P5's entry is not named by index"
    assert "max over peptide rows" in text or \
        "max runs over\nthe PEPTIDE's rows" in text or \
        "the entry whose max runs over" in text, \
        "the reason for choosing that entry is not given"
    # The other entry must be promised as a reported secondary.
    assert "is **also reported**" in text, \
        "the mirror entry is not promised as a secondary"


def test_the_run_parameters_are_part_of_the_claim():
    """Seed, dropout and device are pinned, and non-determinism is disclosed.

    A fold that is not bit-reproducible is still usable, but only if the
    document says so and says how far from identical it is.
    """
    text = PREREG.read_text()
    for pin in ("`seed=0", "lm_dropout=0.3", 'esmc_precision="fp32"',
                "set_kernel_backend(None)", 'device="mps"'):
        assert pin in text, f"{pin} is not pinned"
    assert "not bit-identical" in text.lower() or \
        "NOT bit-identical" in text, "non-determinism is not disclosed"
    assert "1.9e-3" in text, "the dropout sensitivity is not quoted"
    assert "not bit-identical to CUDA" in text, \
        "the device difference from the hosted path is not disclosed"


def test_amendment_2_retracted_nothing():
    """P1-P4 and the three arms survive the second amendment too."""
    text = PREREG.read_text()
    assert "P1-P4 stand exactly as written" in text
    assert "The three arms stay three" in text
    for ghost in ("**C3", "**C4"):
        assert ghost not in text, f"{ghost} is a fourth arm"
    assert "One fold per (allele, peptide) still means one" in text


def test_b2m_is_the_mature_chain_not_the_precursor():
    """P61769 is 119 residues including a 20-residue signal peptide."""
    assert len(ra.B2M_MATURE) == 99
    assert ra.B2M_MATURE.startswith("IQRTPKIQVY")


# ── the cost is what the pre-registration claims ─────────────────────


@pytest.mark.skipif(not LABELS.exists(),
                    reason="labels.tsv is gitignored (Wells 2020 is not open "
                           "access); run scripts/tesla_benchmark/fetch.sh")
def test_every_tesla_allele_resolves_and_the_cost_is_as_registered(manifest):
    """No row may be unfoldable, and the bill must match the document.

    A missing allele would silently shrink the peptide set, which the
    pre-registration forbids ("the budget is not a reason to narrow the
    peptide set after the fact").
    """
    rows = list(csv.DictReader(LABELS.open(), delimiter="\t"))
    assert len(rows) == 608

    unknown = sorted({r["allele"] for r in rows} - set(manifest))
    assert not unknown, f"alleles with no resolved chain: {unknown}"

    total = sum(manifest[r["allele"]]["construct_len"] + len(ra.B2M_MATURE)
                + int(float(r["length"])) for r in rows)
    assert total == 238_784, total
    assert round(total / 10_000, 1) == 23.9

    longest = max(manifest[r["allele"]]["construct_len"] + len(ra.B2M_MATURE)
                  + int(float(r["length"])) for r in rows)
    assert longest <= 768, (
        f"{longest} tokens exceeds the on-demand fold limit; the pilot would "
        "have to go through the Batch API")


# ── against the live database ────────────────────────────────────────


@pytest.mark.network
def test_imgt_still_serves_what_the_manifest_pinned(manifest):
    """Re-fetch and compare. SKIP if unreachable, FAIL if it disagrees."""
    try:
        resolved = ra.resolve(verbose=False)
    except Exception as exc:                      # noqa: BLE001
        import requests
        if isinstance(exc, requests.RequestException):
            pytest.skip(f"IPD-IMGT/HLA unreachable: {type(exc).__name__}")
        raise

    for two, row in sorted(manifest.items()):
        live = resolved[two]
        assert live["construct_sha256"] == row["construct_sha256"], (
            f"{two}: IMGT now serves a different chain than the manifest "
            f"pins. A pre-registered analysis depends on this sequence; do "
            f"not regenerate the manifest without recording that it moved.")
        assert live["imgt_release"] == row["imgt_release"], (
            two, live["imgt_release"], row["imgt_release"])


def test_the_manifest_is_actually_tracked_by_git():
    """The root .gitignore has a blanket ``*.tsv``.

    The manifest exists to be COMMITTED -- it pins the sequences a
    pre-registered analysis depends on. Excluded, every assertion above
    still passes on the machine that generated it and the file simply
    does not exist for anyone else. A negation in the benchmark's own
    .gitignore overrides the blanket pattern, and this holds it there.
    """
    import subprocess
    out = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(MANIFEST.relative_to(REPO))],
        cwd=REPO, capture_output=True, text=True)
    assert out.returncode == 0, (
        f"{MANIFEST.name} is not tracked by git. The root .gitignore's "
        f"`*.tsv` is excluding it; the negation in "
        f"scripts/tesla_benchmark/.gitignore is what keeps it in.")
