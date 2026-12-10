"""A Bio-USD file says what it is a sample OF, or stays silent.

Bio-USD 0.5.0 could describe a population in eleven ways and say nothing
about where it came from. 0.6.0 adds six optional keys to the root
layer's custom data -- organism, tissue, disease, developmental stage,
assay, and what kind of thing the sample is -- spelled in the ontologies
of CZI's cross-modality schema 1.0.0 so a stage is describable in the
vocabulary their federated data service indexes on.

Three properties are worth more than the field list, and each has its
own test below:

* **Absence is never a finding.** A stage that asserts no provenance is
  conforming and draws no warning, so this check cannot change the
  verdict on any file written before 0.6.0. The alternative -- warning
  about a missing key -- would have turned every existing example and
  every Cognisom-written scene red, and would have pressured a writer
  into filling the key with something plausible.
* **A malformed value is refused at the writer, not defaulted.** An
  out-of-set cell token can be clamped because it mislabels one instance
  a consumer can see. A wrong ``bio:sample:tissueTerm`` is a claim about
  the whole file, it reads as a citation, and it is in range by
  construction -- no later check can catch it.
* **One implementation of the rule.** The writer and the validator both
  call :func:`sample_problem`. This package has already shipped a writer
  and a schema file that disagreed on an attribute each.

The CURIEs quoted here were resolved against EBI OLS4 on 2026-12-10, not
recalled. ``EFO`` is the one that is not an OBO PURL, which is exactly
the sort of base that gets retyped once and believed forever.
"""
from __future__ import annotations

import ast
import pathlib

import pytest

from cognisom.biousd import standard as biousd
from cognisom.biousd.standard.vocabulary import (
    CELL_CURIE_PREFIXES, CORE_LAYER_DATA, CZI_TISSUE_TYPES, LAYER_DATA,
    ONTOLOGY_PREFIXES, SAMPLE_KEYS, SAMPLE_KEYS_BY_NAME, SAMPLE_NAMESPACE,
    TISSUE_TYPES, VERSION, is_curie, iri_for, sample_problem)

PKG = pathlib.Path(biousd.__file__).parent
REPO = pathlib.Path(__file__).resolve().parents[1]

#: A whole, legal sample description. Prostate, because that is what the
#: shipped examples and the demo patient are.
GOOD = {
    "bio:sample:organismTerm": "NCBITaxon:9606",
    "bio:sample:tissueTerm": "UBERON:0002367",
    "bio:sample:diseaseTerm": "MONDO:0008315",
    "bio:sample:developmentStageTerm": "HsapDv:0000087",
    "bio:sample:tissueType": "in silico",
}

#: The field each key maps to in cross-modality 1.0.0. Pinned because
#: these are not our names: they are the spelling an outside consumer
#: will look for, and getting one wrong silently breaks the only thing
#: these keys are for.
CROSS_MODALITY = {
    "bio:sample:organismTerm": "organism_ontology_term_id",
    "bio:sample:tissueTerm": "tissue_ontology_term_id",
    "bio:sample:tissueType": "tissue_type",
    "bio:sample:diseaseTerm": "disease_ontology_term_id",
    "bio:sample:developmentStageTerm": "development_stage_ontology_term_id",
    "bio:sample:assayTerm": "assay_ontology_term_id",
}


def _cells(n=4):
    return [dict(position=(float(i) * 15.0, 0.0, 0.0), cell_id=i,
                 cell_type="cancer", ontology_term="NCIT:C2919",
                 phase="G1", age=1.0, alive=True, volume=1.0, scale_um=14.0)
            for i in range(n)]


def _written(tmp_path, name, **kwargs):
    """A stage written by the reference writer, and its validation report.

    A fresh filename per case: ``Usd.Stage.Open`` returns the cached
    stage for a path already open in the process, so reusing one name
    across cases silently validates the first file every time.
    """
    path = str(tmp_path / f"{name}.usdc")
    biousd.write_cells(path, _cells(), **kwargs)
    return biousd.read_stage(path), biousd.validate(path)


def _codes(report):
    return [issue.code for issue in report.issues]


# ── the field list is theirs, not ours ──────────────────────────────


def test_the_six_keys_are_the_cross_modality_required_fields():
    assert len(SAMPLE_KEYS) == 6
    assert {k.name: k.cross_modality for k in SAMPLE_KEYS} == CROSS_MODALITY


def test_every_descriptive_key_sits_under_one_namespace():
    for key in SAMPLE_KEYS:
        assert key.name.startswith(SAMPLE_NAMESPACE), key.name


def test_a_key_is_either_a_curie_or_a_token_never_both():
    for key in SAMPLE_KEYS:
        has_prefixes, has_tokens = bool(key.prefixes), key.tokens is not None
        assert has_prefixes != has_tokens, key.name


def test_layer_data_is_the_core_keys_plus_every_descriptive_key():
    """``LAYER_DATA`` stays the one answer to "what may appear here"."""
    assert set(LAYER_DATA) == set(CORE_LAYER_DATA) | set(SAMPLE_KEYS_BY_NAME)
    assert len(CORE_LAYER_DATA) == 4 and len(SAMPLE_KEYS_BY_NAME) == 6


def test_exactly_one_tissue_type_is_our_own_extension():
    """``in silico`` is the departure, and it is the only one.

    Their closed set is three values. A stage carrying ours is not
    submittable as cross-modality-conforming, so the count of things we
    added is a number worth holding at one.
    """
    assert set(CZI_TISSUE_TYPES) == {"tissue", "organoid", "cell culture"}
    ours = set(TISSUE_TYPES) - set(CZI_TISSUE_TYPES)
    assert ours == {"in silico"}


def test_the_spec_names_the_departure_rather_than_burying_it():
    spec = biousd.render_spec_markdown()
    assert "## Descriptive metadata (0.6.0)" in spec
    for key in SAMPLE_KEYS:
        assert f"`{key.name}`" in spec, key.name
        assert f"`{key.cross_modality}`" in spec, key.cross_modality
    assert "not** submittable as cross-modality-conforming" in spec
    assert "cross-modality/1.0.0/schema.md" in spec


# ── the cell ontologies stay narrow ─────────────────────────────────


def test_a_sample_ontology_is_not_admissible_as_a_cell_identity():
    """Widening one set must not widen the other.

    A cell's identity is a cell type. An anatomy or disease term there
    is a category error that a reader would nonetheless believe, so the
    sample ontologies must not leak into ``bio:cell:ontologyTerm``.
    """
    assert is_curie("CL:0000625") and is_curie("NCIT:C2919")
    for curie in ("UBERON:0002367", "MONDO:0008315", "NCBITaxon:9606",
                  "HsapDv:0000087", "EFO:0022605", "PATO:0000461"):
        assert not is_curie(curie), curie


def test_the_cell_prefixes_are_a_strict_subset_of_the_registry():
    assert set(CELL_CURIE_PREFIXES) == {"CL", "NCIT"}
    assert set(CELL_CURIE_PREFIXES) < set(ONTOLOGY_PREFIXES)
    assert set(biousd.CURIE_PREFIXES) == set(CELL_CURIE_PREFIXES)


def test_every_prefix_a_key_allows_is_in_the_registry():
    for key in SAMPLE_KEYS:
        for prefix in key.prefixes:
            assert prefix in ONTOLOGY_PREFIXES, (key.name, prefix)


def test_efo_does_not_resolve_at_an_obo_purl():
    """The one base that is not purl.obolibrary.org/obo/.

    Guessing the OBO form would produce a URL that looks right and 404s,
    which is worse than no URL at all.
    """
    assert iri_for("EFO:0022605") == "http://www.ebi.ac.uk/efo/EFO_0022605"
    assert "obolibrary" not in ONTOLOGY_PREFIXES["EFO"]
    for prefix, base in ONTOLOGY_PREFIXES.items():
        if prefix != "EFO":
            assert base.startswith("http://purl.obolibrary.org/obo/"), prefix


def test_iri_for_expands_every_term_the_vocabulary_admits():
    assert iri_for("UBERON:0002367") == \
        "http://purl.obolibrary.org/obo/UBERON_0002367"
    for curie in GOOD.values():
        if ":" in curie:
            assert iri_for(curie), curie


# ── absence is never a finding ──────────────────────────────────────


def test_a_stage_that_asserts_no_provenance_is_clean(tmp_path):
    """The property that makes this change safe to ship.

    No warning for a missing key, so no file written before 0.6.0 can
    have its verdict changed by this check.
    """
    info, report = _written(tmp_path, "silent")
    assert not any(k.startswith(SAMPLE_NAMESPACE) for k in info.layer_data)
    assert not [c for c in _codes(report) if c.startswith("layer.sample")]


def test_an_older_stage_draws_no_sample_finding(tmp_path):
    """A 0.5.0 file, read by a 0.6.0 validator."""
    path = str(tmp_path / "old.usdc")
    biousd.write_cells(path, _cells())
    from pxr import Usd
    stage = Usd.Stage.Open(path)
    layer = stage.GetRootLayer()
    data = dict(layer.customLayerData)
    data["bio:version"] = "0.5.0"
    layer.customLayerData = data
    layer.Save()
    del stage
    report = biousd.validate(path)
    assert not [c for c in _codes(report) if c.startswith("layer.sample")]


def test_a_whole_description_is_clean_too(tmp_path):
    info, report = _written(tmp_path, "described", sample=GOOD)
    for key, value in GOOD.items():
        assert info.layer_data[key] == value
    assert not [c for c in _codes(report) if c.startswith("layer.sample")]
    assert report.ok


# ── a malformed value is refused, and reported ──────────────────────


@pytest.mark.parametrize("key,value", [
    ("bio:sample:organismTerm", "UBERON:0002367"),    # wrong ontology
    ("bio:sample:tissueTerm", "CL:0000625"),          # a cell term
    ("bio:sample:diseaseTerm", "prostate cancer"),    # a label, not a term
    ("bio:sample:tissueTerm", ""),                    # empty, not omitted
    ("bio:sample:tissueType", "in vitro"),            # outside the set
    ("bio:sample:tissueType", "simulated"),           # not our token either
    ("bio:sample:organism", "NCBITaxon:9606"),        # the label half
])
def test_the_writer_refuses_it_rather_than_defaulting(tmp_path, key, value):
    with pytest.raises(ValueError) as caught:
        biousd.write_cells(str(tmp_path / f"bad_{abs(hash((key, value)))}.usdc"),
                           _cells(), sample={key: value})
    assert key in str(caught.value)


def test_the_validator_reports_a_malformed_value_that_reached_a_file(tmp_path):
    """A file can be authored by anything, so the check cannot live only
    in our writer."""
    path = str(tmp_path / "tampered.usdc")
    biousd.write_cells(path, _cells(), sample=GOOD)
    from pxr import Usd
    stage = Usd.Stage.Open(path)
    layer = stage.GetRootLayer()
    data = dict(layer.customLayerData)
    data["bio:sample:tissueTerm"] = "CL:0000625"
    layer.customLayerData = data
    layer.Save()
    del stage
    report = biousd.validate(path)
    assert not report.ok
    bad = [i for i in report.issues if i.code == "layer.sample"]
    assert len(bad) == 1
    # The message IS the vocabulary's, not a second copy of the rule.
    assert bad[0].message == sample_problem(
        "bio:sample:tissueTerm", "CL:0000625")


def test_an_unknown_sample_key_warns_without_failing_the_file(tmp_path):
    """A typo or a private extension. Telling the user beats ignoring it,
    and it is not an error because the rest of the file is still fine."""
    path = str(tmp_path / "extended.usdc")
    biousd.write_cells(path, _cells(), sample=GOOD)
    from pxr import Usd
    stage = Usd.Stage.Open(path)
    layer = stage.GetRootLayer()
    data = dict(layer.customLayerData)
    data["bio:sample:organsim"] = "NCBITaxon:9606"
    layer.customLayerData = data
    layer.Save()
    del stage
    report = biousd.validate(path)
    assert report.ok, "an unknown key is not an error"
    assert "layer.sampleKey" in _codes(report)


def test_empty_is_an_error_because_omitting_the_key_already_says_it():
    """Unlike a per-cell primvar there is no slot that must be filled."""
    problem = sample_problem("bio:sample:tissueTerm", "")
    assert problem and "omit the key" in problem


def test_the_rule_has_one_implementation():
    """``validate.py`` must not carry its own copy of the prefix lists."""
    source = (PKG / "validate.py").read_text()
    assert "sample_problem" in source
    for prefix in ("UBERON", "NCBITaxon", "MONDO", "HsapDv"):
        assert prefix not in source, (
            f"{prefix} is spelled in validate.py; the prefix lists belong "
            "to the vocabulary alone")


# ── Cognisom's own writer passes it in ──────────────────────────────


def test_cognisoms_writer_calls_the_helper():
    """The guard against this shipping as a vocabulary nobody writes.

    An AST scan, not a grep: the dominant defect in this repo is a
    capability implemented, tested, and never passed in.
    """
    source = (REPO / "cognisom" / "biousd" / "usd_writer.py").read_text()
    calls = [n for n in ast.walk(ast.parse(source))
             if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "sample_layer_data"]
    assert len(calls) == 1, "usd_writer does not call sample_layer_data"


def test_a_cognisom_scene_says_it_is_simulated_with_no_caller_help(tmp_path):
    """Every cell this writer authors came out of the simulator.

    So ``in silico`` is a default, not a caller's duty -- a provenance
    claim that each call site has to remember is one that will be
    missing from most files.
    """
    from cognisom.biousd import usd_writer
    path = str(tmp_path / "cognisom_default.usdc")
    usd_writer.write_cells(path, _cells(), camera=False, geometry=False)
    info = biousd.read_stage(path)
    assert info.layer_data["bio:sample:tissueType"] == "in silico"
    assert info.layer_data["bio:version"] == VERSION


def test_a_caller_cannot_claim_a_cognisom_scene_was_measured(tmp_path):
    from cognisom.biousd import usd_writer
    path = str(tmp_path / "cognisom_claimed.usdc")
    usd_writer.write_cells(path, _cells(), camera=False, geometry=False,
                           sample={"bio:sample:tissueType": "tissue",
                                   "bio:sample:tissueTerm": "UBERON:0002367"})
    info = biousd.read_stage(path)
    assert info.layer_data["bio:sample:tissueType"] == "in silico"
    assert info.layer_data["bio:sample:tissueTerm"] == "UBERON:0002367"


def test_a_cognisom_scene_still_conforms(tmp_path):
    from cognisom.biousd import usd_writer
    path = str(tmp_path / "cognisom_conforms.usdc")
    usd_writer.write_cells(path, _cells(), camera=False, geometry=False,
                           sample=GOOD)
    report = biousd.validate(path)
    assert report.ok, report.describe()


# ── the shipped corpus demonstrates it ──────────────────────────────


def test_the_slab_example_says_what_it_is_a_sample_of():
    """Every file in examples/ is synthetic and until now none said so."""
    info = biousd.read_stage(str(PKG / "examples" / "tissue_slab_10k_cells.usdc"))
    assert info.layer_data["bio:sample:tissueType"] == "in silico"
    assert info.layer_data["bio:sample:tissueTerm"] == "UBERON:0002367"
    assert info.layer_data["bio:sample:organismTerm"] == "NCBITaxon:9606"


def test_the_slab_example_claims_no_assay():
    """It came from a seeded generator. The key is omitted, not filled
    with something plausible."""
    info = biousd.read_stage(str(PKG / "examples" / "tissue_slab_10k_cells.usdc"))
    assert "bio:sample:assayTerm" not in info.layer_data


def test_the_minimal_example_stays_minimal():
    """It documents the required floor, and none of this is required."""
    info = biousd.read_stage(str(PKG / "examples" / "minimal_200_cells.usda"))
    assert not [k for k in info.layer_data if k.startswith(SAMPLE_NAMESPACE)]


# ── the documents that go out with a release ─────────────────────────


def test_the_zenodo_landing_page_discloses_the_departure():
    """`.zenodo.json` is the DOI page's description, read from the REPO.

    For 0.5.0 it still described 0.2.0's contents, because nothing
    checked it at all -- it was the one release document with no test.
    Someone deciding whether to write to this format reads that page, so
    the one value we added to somebody else's closed set has to be
    visible there and not only in SPEC.md.
    """
    import json
    data = json.loads((PKG / ".zenodo.json").read_text())
    description = data["description"]
    ours = (set(TISSUE_TYPES) - set(CZI_TISSUE_TYPES)).pop()
    assert ours in description, f"{ours} is not disclosed on the DOI page"
    assert "cross-modality" in description
    assert data["license"] == "Apache-2.0"


def test_the_zenodo_description_quotes_no_release_number():
    """So it cannot go stale on a version.

    Not a style rule: the 0.2.0-for-six-weeks failure was a typed number
    in a document nobody re-read. A description that names no release
    stays true across releases.
    """
    import re
    data = __import__("json").loads((PKG / ".zenodo.json").read_text())
    found = re.findall(r"\b\d+\.\d+\.\d+\b", data["description"])
    assert not found, f"release numbers typed into the DOI description: {found}"


def test_the_readme_changelog_has_an_entry_for_this_version():
    """The publishable suite checks the version string is present; this
    checks the entry actually describes the keys it added."""
    readme = (PKG / "README.md").read_text()
    entry = readme.split(f"**{VERSION}**", 1)
    assert len(entry) == 2, f"no {VERSION} changelog entry"
    body = entry[1].split("**0.5.0**", 1)[0]
    for key in SAMPLE_KEYS:
        assert key.name in body, f"{key.name} is not in the {VERSION} entry"
