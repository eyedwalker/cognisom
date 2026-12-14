"""The Bio-USD vocabulary, as data.

Everything else in this package reads this module: the writer authors
exactly these primvars, the reader looks for exactly them, the
validator checks exactly them, and SPEC.md is rendered from them. A
vocabulary that lives in prose drifts from the code that implements it
-- this project's own writer and schema file disagreed on one attribute
each by the time anyone compared them -- so here it lives in one place
and the prose is generated.

WHAT BIO-USD IS
---------------
A convention for carrying a population of biological cells in an
OpenUSD stage so that any OpenUSD tool can draw it and any
ontology-aware tool can join it to other data. It adds no prim types.
Cells are instances of a ``UsdGeom.PointInstancer``; their biology is a
set of ``varying`` primvars on that instancer, one value per instance.
That is the whole mechanism, and it is why a Bio-USD file opens in
usdview, Omniverse, Houdini or Blender with nothing installed.

Identity is the part that reaches outside this file. ``bio:cell:type``
is a coarse token for renderers; ``bio:cell:ontologyTerm`` is a Cell
Ontology or NCI Thesaurus CURIE, the identifier CZ CELLxGENE, the Human
Cell Atlas and Tabula Sapiens annotate with, so a scene written here
can be joined to their 150 million cells without a translation table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

#: Semantic version of the vocabulary. A stage records the version it
#: was written to in its layer data as ``bio:version``.
#:
#: THIS IS THE DRAFT IN THIS TREE, not necessarily what anyone can
#: install. The two were the same number for most of this package's life
#: and a reader cannot tell them apart by looking, which is how 0.6.0
#: reached three public Cognisom surfaces as a released, archived
#: version: the roadmap row, both ``pip install`` commands on
#: ``?page=biousd`` and the served ``audit.html`` all composed their
#: claim out of this constant. Two of those were instructions that no
#: longer resolved -- ``@v0.6.0`` is not a tag -- where the previous
#: deploy's ``@v0.5.0`` did. Anything stating what a reader can GET must
#: read ``ARCHIVED_VERSION`` below instead.
VERSION = "0.6.0"

#: The newest version that is actually RELEASED AND ARCHIVED: a tag on
#: the public mirror and a Zenodo record. Bump it in the same change
#: that cuts the release, not in the change that starts the next draft.
#:
#: Held to ``CITATION.cff`` by
#: ``test_biousd_is_publishable.py::test_the_archived_version_is_the_one_citation_cff_has_a_doi_for``
#: so it cannot drift from the file that records the DOIs, and against
#: the mirror's real tags by the network-marked test beside it.
ARCHIVED_VERSION = "0.5.0"

#: Version DOI of ``ARCHIVED_VERSION`` -- NOT of ``VERSION``. Quoting
#: this one beside ``VERSION`` is how ``?page=biousd`` came to attribute
#: 0.5.0's record to 0.6.0.
ARCHIVED_VERSION_DOI = "10.5281/zenodo.25018466"

#: Concept DOI: resolves to whatever is newest-archived, so it is the
#: one to cite and the one that stays correct across releases.
CONCEPT_DOI = "10.5281/zenodo.23603569"

#: The codeless applied API schema that declares the primvars below on a
#: PointInstancer (since 0.2.0). Its identifier is what a file carries in
#: ``apiSchemas``; its TfType is LIBRARY_NAME proper-cased plus the
#: identifier, ``BioUsdBioCellAPI``, which is what usdGenSchema derives
#: and what the plugin's ``plugInfo.json`` declares. Schema-family
#: versioning (``BioCellAPI_1``) is reserved for an incompatible change
#: and is independent of VERSION above: this vocabulary version knows
#: version 0 of the family only.
API_SCHEMA = "BioCellAPI"
LIBRARY_NAME = "bioUsd"
CARRIER_PRIM_TYPE = "PointInstancer"

#: The 0.4.0 carriers and their applied API schemas. Separate schemas
#: rather than one, because a stage may carry vessels and no cells (an
#: angiography) or cells and no vessels (a dissociated suspension), and
#: a single schema would make each a lie about the other.
VESSEL_API_SCHEMA = "BioVesselAPI"
VESSEL_CARRIER_PRIM_TYPE = "BasisCurves"
FIELD_API_SCHEMA = "BioFieldAPI"
FIELD_CARRIER_PRIM_TYPE = "Scope"

#: The version from which a writer is expected to record UsdProfiles
#: claims (see :mod:`.profiles`); an older file without them is not
#: warned about, because the convention did not exist when it was written.
CLAIMS_SINCE = (0, 2)

#: UsdProfiles capability names the plugin declares (OpenUSD 26.08+
#: reads them; earlier versions ignore the block). Reverse-domain tokens
#: under the one mandatory root ``usd``. :mod:`.profiles` carries their
#: documentation and the graph edges; the names live here so SPEC.md can
#: be rendered from this module alone.
CAPABILITY_ROOT = "usd"
CAPABILITY_BIOUSD = "biousd"
CAPABILITY_CELLS = "biousd.cells"
CAPABILITY_ONTOLOGY = "biousd.ontology"
#: The 0.4.0 carriers, as their own capabilities. Separate from
#: `biousd.cells` because a stage may carry one without the other, and a
#: consumer that can draw cells but not curves needs to know which of
#: the two it is being handed.
CAPABILITY_VASCULATURE = "biousd.vasculature"
CAPABILITY_FIELDS = "biousd.fields"
PROFILE_V1 = "biousd.profile_v1"

#: One stage unit is one micrometre. Cell positions and diameters are
#: in micrometres; this is what ``metersPerUnit`` must say.
METERS_PER_UNIT = 1e-6

#: Every ontology this vocabulary knows, and where each resolves. The
#: bases were checked one by one against EBI OLS4 on 2026-12-10, because
#: an IRI base is exactly the kind of string that is retyped once and
#: believed forever: ``EFO`` is the one that is NOT an OBO PURL, and
#: guessing ``purl.obolibrary.org/obo/EFO_`` would have produced a URL
#: that looks right and 404s.
ONTOLOGY_PREFIXES: Dict[str, str] = {
    # Cell identity -- ``bio:cell:ontologyTerm``.
    "CL": "http://purl.obolibrary.org/obo/CL_",
    "NCIT": "http://purl.obolibrary.org/obo/NCIT_",
    # Sample description -- ``bio:sample:*`` (0.6.0).
    "NCBITaxon": "http://purl.obolibrary.org/obo/NCBITaxon_",
    "UBERON": "http://purl.obolibrary.org/obo/UBERON_",
    "MONDO": "http://purl.obolibrary.org/obo/MONDO_",
    "PATO": "http://purl.obolibrary.org/obo/PATO_",
    "HsapDv": "http://purl.obolibrary.org/obo/HsapDv_",
    "MmusDv": "http://purl.obolibrary.org/obo/MmusDv_",
    "ZFS": "http://purl.obolibrary.org/obo/ZFS_",
    "WBls": "http://purl.obolibrary.org/obo/WBls_",
    "FBdv": "http://purl.obolibrary.org/obo/FBdv_",
    "EFO": "http://www.ebi.ac.uk/efo/EFO_",
}

#: The prefixes a ``bio:cell:ontologyTerm`` may carry. NARROWER than
#: :data:`ONTOLOGY_PREFIXES` on purpose: a cell's identity is a cell
#: type, so an anatomical or disease term there is a category error that
#: a reader would nonetheless believe. Widening this set is the kind of
#: convenience that turns "this cell is a prostate gland" into data.
CELL_CURIE_PREFIXES: Tuple[str, ...] = ("CL", "NCIT")

#: The ontology prefixes a ``bio:cell:ontologyTerm`` may carry, and
#: where each resolves. Both are OBO-registered. The value is a CURIE
#: such as ``CL:0000625``; an empty string means "identity not
#: asserted", which is honest and a reader can handle, where a wrong
#: term is a citation that will be believed.
CURIE_PREFIXES: Dict[str, str] = {
    prefix: ONTOLOGY_PREFIXES[prefix] for prefix in CELL_CURIE_PREFIXES}
CURIE_RE = re.compile(
    r"^(" + "|".join(CELL_CURIE_PREFIXES) + r"):[0-9A-Za-z]+$")

#: The shape of a CURIE, with no opinion on the prefix. Used to read the
#: prefix off a value so it can be checked against the set the key in
#: hand allows -- which differs per key, so one regex cannot do it.
TERM_RE = re.compile(r"^([A-Za-z][0-9A-Za-z]*):([0-9A-Za-z]+)$")

#: Coarse lineage tokens, for a renderer that has only the token.
#: ``normal`` is a state, not a lineage, and carries no ontology term;
#: it is kept because every engine has cells it has not typed further.
CELL_TYPES: Tuple[str, ...] = (
    "normal", "cancer", "immune", "stromal", "endothelial",
    "basal", "luminal", "neuroendocrine", "stem", "fibroblast",
)

#: Cell-cycle phases.
CELL_PHASES: Tuple[str, ...] = ("G0", "G1", "S", "G2", "M")


@dataclass(frozen=True)
class Primvar:
    """One per-instance attribute of the convention."""

    name: str
    usd_type: str           # the Sdf value type name, e.g. "int[]"
    required: bool
    description: str
    tokens: Optional[Tuple[str, ...]] = None
    units: str = ""
    minimum: Optional[float] = None

    #: Every Bio-USD primvar is per instance.
    interpolation: str = "varying"


#: The per-cell primvars, in the order a writer authors them. Only the
#: first two are required for conformance; the rest are typed when
#: present.
CELL_PRIMVARS: Tuple[Primvar, ...] = (
    Primvar("bio:cell:id", "int[]", True,
            "Stable identifier, unique within the stage."),
    Primvar("bio:cell:type", "token[]", True,
            "Coarse lineage, for a consumer that has only the token.",
            tokens=CELL_TYPES),
    Primvar("bio:cell:ontologyTerm", "token[]", False,
            "Cell Ontology (CL) or NCI Thesaurus (NCIT) CURIE naming the "
            "cell's identity; empty when not asserted."),
    Primvar("bio:cell:phase", "token[]", False,
            "Cell-cycle phase.", tokens=CELL_PHASES),
    Primvar("bio:cell:age", "float[]", False,
            "Time since the cell's last division.", units="h", minimum=0.0),
    Primvar("bio:cell:alive", "bool[]", False,
            "Viability. A dead cell may be kept in the stage for an "
            "animation; a consumer that counts cells should check it."),
    Primvar("bio:cell:volume", "float[]", False,
            "Volume relative to the type's resting volume (1.0 = resting). "
            "The instance scale carries the absolute diameter in um.",
            minimum=0.0),
    # The two state variables added in 0.3.0. Both are OPTIONAL, and a
    # writer must leave them UNAUTHORED rather than defaulted when its
    # engine does not model them, because their "empty" values are real
    # measurements: 0 mmHg is anoxia and 0.0 surface class I is complete
    # immune escape. A writer that defaults them publishes a dead,
    # invisible tumour and the file still conforms.
    #
    # bio:cell:oxygen is in mmHg ON PURPOSE. Engines normalise oxygen
    # differently -- a fraction of an atmosphere, a fraction of
    # arterial, a dimensionless 0-1 -- and this codebase shipped two
    # such scales, 1.6x apart, which met without a conversion exactly
    # where the difference changed an outcome (see
    # cognisom/core/antigen_presentation.py). A stage is read by tools
    # nobody here wrote, so the unit is named in the vocabulary and the
    # writer converts.
    Primvar("bio:cell:oxygen", "float[]", False,
            "Partial pressure of oxygen at the cell. Arterial blood is "
            "about 100, normoxic tissue 40-60, hypoxic below about 10, "
            "anoxic below about 0.1. Absent, not 0.0, when the engine "
            "does not model oxygen.",
            units="mmHg", minimum=0.0),
    Primvar("bio:cell:mhc1", "float[]", False,
            "Surface MHC class I relative to this cell type's "
            "unperturbed level (1.0 = unperturbed, 0.0 = none on the "
            "surface). The SURFACE level, not the transcript: under "
            "hypoxia the two move in OPPOSITE directions -- class I "
            "mRNA rises while the protein is degraded -- so only the "
            "surface says what a cytotoxic T cell can see. Absent, not "
            "1.0, when unmodelled.",
            minimum=0.0),
    Primvar("bio:cell:peptide", "token[]", False,
            "The peptide whose presentation this cell is reported for, "
            "as a bare amino-acid sequence in one-letter code. The "
            "empty token means this cell presents none of it -- which "
            "is a measurement, not missing data, because a cell without "
            "the variant cannot display the neoantigen. A stage may "
            "report only one peptide per population; to carry several, "
            "author one population per peptide.",
            minimum=None),
    Primvar("bio:cell:peptideOccupancy", "float[]", False,
            "Share of this cell's surface MHC class I carrying the "
            "peptide named in bio:cell:peptide (1.0 = every molecule, "
            "0.0 = none). Together with bio:cell:mhc1 this is what a T "
            "cell specific for that peptide can actually see: the two "
            "multiply, so a cell may be invisible either by losing "
            "class I from its surface or by loading little of this "
            "peptide onto what remains, and the pair distinguishes "
            "those. Absent, not 1.0, when unmodelled.",
            minimum=0.0),
)

PRIMVARS_BY_NAME: Dict[str, Primvar] = {p.name: p for p in CELL_PRIMVARS}
REQUIRED_PRIMVARS: Tuple[str, ...] = tuple(
    p.name for p in CELL_PRIMVARS if p.required)

#: What kind of thing a sample is. The first three are the closed set
#: of CZI's cross-modality schema 1.0.0; ``in silico`` is Bio-USD's own
#: and has no counterpart there. It is here because the alternative is
#: worse: without it a simulated population is INDISTINGUISHABLE from an
#: unannotated measured one, and a prediction that cannot be told from a
#: measurement is the failure mode this whole convention exists to avoid.
#: A stage carrying it is not submittable as cross-modality-conforming
#: until that schema gains the term; :data:`CZI_TISSUE_TYPES` is kept
#: beside it so a consumer can tell which values are theirs.
CZI_TISSUE_TYPES: Tuple[str, ...] = ("tissue", "organoid", "cell culture")
TISSUE_TYPES: Tuple[str, ...] = CZI_TISSUE_TYPES + ("in silico",)


@dataclass(frozen=True)
class SampleKey:
    """One descriptive-metadata key in the root layer's custom data."""

    name: str
    description: str
    #: Ontology prefixes the value may carry; empty for a token key.
    prefixes: Tuple[str, ...] = ()
    #: Allowed values, for a key whose value is a token, not a CURIE.
    tokens: Optional[Tuple[str, ...]] = None
    #: The field this maps to in CZI's cross-modality schema 1.0.0.
    cross_modality: str = ""


#: Descriptive metadata: what the population is a sample OF, as opposed
#: to what it contains. New in 0.6.0, every key OPTIONAL -- a stage that
#: asserts nothing about its provenance is conforming, because a writer
#: that does not know the answer must be able to stay silent rather than
#: guess, and a guessed UBERON term is a citation that will be believed.
#:
#: The keys are the REQUIRED fields of CZI's cross-modality schema 1.0.0
#: (Approved; https://github.com/chanzuckerberg/data-guidance), chosen so
#: that a Bio-USD stage can be described in the vocabulary their
#: federated data service indexes on, without a translation table. That
#: schema pairs each term id with a human-readable label it annotates
#: itself ("System MUST annotate"); Bio-USD carries only the TERM. A
#: label beside a CURIE is derivable from it, and a derivable value
#: stored twice is a value that goes stale beside a fresh one -- which is
#: exactly how this package shipped a README quoting 0.2.0 for six weeks.
SAMPLE_KEYS: Tuple[SampleKey, ...] = (
    SampleKey("bio:sample:organismTerm",
              "Species the sample is of, as an NCBI Taxonomy CURIE. "
              "`NCBITaxon:9606` is Homo sapiens.",
              prefixes=("NCBITaxon",),
              cross_modality="organism_ontology_term_id"),
    SampleKey("bio:sample:tissueTerm",
              "Anatomical site, as an Uberon CURIE. `UBERON:0002367` is "
              "prostate gland.",
              prefixes=("UBERON",),
              cross_modality="tissue_ontology_term_id"),
    SampleKey("bio:sample:tissueType",
              "What kind of thing the sample is.",
              tokens=TISSUE_TYPES,
              cross_modality="tissue_type"),
    SampleKey("bio:sample:diseaseTerm",
              "Disease state, as a Mondo CURIE, or `PATO:0000461` "
              "(normal) for an unaffected sample.",
              prefixes=("MONDO", "PATO"),
              cross_modality="disease_ontology_term_id"),
    SampleKey("bio:sample:developmentStageTerm",
              "Developmental stage, as a CURIE from the stage ontology "
              "of the organism. `HsapDv:0000087` is human adult stage.",
              prefixes=("HsapDv", "MmusDv", "ZFS", "WBls", "FBdv"),
              cross_modality="development_stage_ontology_term_id"),
    SampleKey("bio:sample:assayTerm",
              "Measurement the sample came from, as an Experimental "
              "Factor Ontology CURIE. Absent on a simulated stage, "
              "which came from no assay.",
              prefixes=("EFO",),
              cross_modality="assay_ontology_term_id"),
)

SAMPLE_KEYS_BY_NAME: Dict[str, SampleKey] = {k.name: k for k in SAMPLE_KEYS}

#: The prefix every descriptive key sits under. A key that starts with
#: it and is not in the vocabulary is a typo or a private extension, and
#: either way a consumer should be told rather than silently ignore it.
SAMPLE_NAMESPACE = "bio:sample:"

#: The keys that are not descriptive metadata: the version and the
#: colour ramp a writer may record for a viewer.
CORE_LAYER_DATA: Dict[str, str] = {
    "bio:version": "The vocabulary version the stage was written to. Required.",
    "bio:colourBy": "Name of the per-cell field driving displayColor, if one is.",
    "bio:colourMin": "Lower end of the colour ramp, in that field's units.",
    "bio:colourMax": "Upper end of the colour ramp, in that field's units.",
}

#: Keys a writer may set in the root layer's ``customLayerData``: the
#: core keys above plus every descriptive key, so this one mapping stays
#: the answer to "what may appear here".
LAYER_DATA: Dict[str, str] = dict(CORE_LAYER_DATA)
LAYER_DATA.update({k.name: k.description for k in SAMPLE_KEYS})

#: Vessel lineage tokens. A lymphatic is in the list because a cell
#: that enters one LEAVES the tissue, which is a different event from
#: entering a blood vessel, and a consumer that cannot tell them apart
#: cannot draw either correctly.
VESSEL_TYPES: Tuple[str, ...] = (
    "capillary", "arteriole", "venule", "sinusoid", "lymphatic",
)

#: Units a field may declare, as a CLOSED set. Closed on purpose: an
#: unchecked unit string is how a normalised 0-1 oxygen ends up read as
#: atmospheres. A unit this version does not know belongs in the next
#: version, not in a free-text attribute.
FIELD_UNITS: Tuple[str, ...] = (
    "mmHg", "mM", "uM", "nM", "pM", "ng/mL", "dimensionless",
)


@dataclass(frozen=True)
class Attr:
    """One single-valued attribute of a carrier (not a per-element primvar)."""

    name: str
    usd_type: str
    required: bool
    description: str
    tokens: Optional[Tuple[str, ...]] = None
    units: str = ""


#: Per-vessel primvars on the vasculature carrier. Interpolation is
#: ``uniform`` -- ONE VALUE PER CURVE, not per vertex -- which is the
#: difference from the cell carrier, where everything is ``varying``.
#: Getting it wrong is silent: a reader without the schema sees
#: ``constant`` and a renderer draws every vessel with the first
#: vessel's values.
#:
#: The centreline and the lumen are GEOMETRY, not primvars: ``points``
#: and ``curveVertexCounts`` carry the path and ``widths`` carries the
#: diameter in micrometres, exactly as ``scales`` carries a cell's
#: diameter. Nothing here duplicates them.
VESSEL_PRIMVARS: Tuple[Primvar, ...] = (
    Primvar("bio:vessel:id", "int[]", True,
            "Stable identifier, unique within the carrier.",
            interpolation="uniform"),
    Primvar("bio:vessel:type", "token[]", True,
            "Vessel lineage.", tokens=VESSEL_TYPES,
            interpolation="uniform"),
    Primvar("bio:vessel:oxygen", "float[]", False,
            "Partial pressure of oxygen IN THE LUMEN -- the value the "
            "vessel supplies to the tissue, not what the tissue around "
            "it has reached. Arterial blood is about 100, a capillary "
            "60-100, a venule 30-40. Same unit as bio:cell:oxygen, and "
            "for the same reason.",
            units="mmHg", minimum=0.0, interpolation="uniform"),
    Primvar("bio:vessel:flow", "float[]", False,
            "Centreline flow velocity. A perfused capillary runs at "
            "roughly 0.5-1; zero means a vessel that is present and "
            "carrying nothing, which is a tumour-vasculature state and "
            "not the same as a vessel that is absent.",
            units="mm/s", minimum=0.0, interpolation="uniform"),
    Primvar("bio:vessel:exchangeRadius", "float[]", False,
            "Krogh radius: the radial distance over which this vessel "
            "supplies tissue. A consumer can draw the supplied "
            "territory from this without re-deriving it.",
            units="um", minimum=0.0, interpolation="uniform"),
)

VESSEL_PRIMVARS_BY_NAME: Dict[str, Primvar] = {
    p.name: p for p in VESSEL_PRIMVARS}
REQUIRED_VESSEL_PRIMVARS: Tuple[str, ...] = tuple(
    p.name for p in VESSEL_PRIMVARS if p.required)

#: A sampled scalar field, as attributes on its own prim. These are
#: ATTRIBUTES, not primvars: a field is not a per-element property of a
#: geometric prim, it is a grid that happens to sit in the same space.
#:
#: The three that decide whether the data means anything are
#: ``units``, ``origin`` and the index order of ``values``. All three
#: are stated here rather than conventional, because a grid read with
#: the wrong index order is not corrupt -- it is a plausible-looking
#: field that is wrong, which is the most expensive kind of wrong.
FIELD_ATTRS: Tuple[Attr, ...] = (
    Attr("bio:field:name", "token", True,
         "What the field is a concentration of: a solute, a gas or a "
         "signal. Free, because a vocabulary of every biological "
         "species is not a thing this standard can close."),
    Attr("bio:field:units", "token", True,
         "Unit of every value. A closed set: see FIELD_UNITS.",
         tokens=FIELD_UNITS),
    Attr("bio:field:gridSize", "int3", True,
         "Voxel counts (nx, ny, nz). `values` must hold exactly "
         "nx*ny*nz entries."),
    Attr("bio:field:origin", "float3", True,
         "THE CENTRE of voxel (0, 0, 0), in the stage's own "
         "coordinates. The centre and not the corner, because that is "
         "what an interpolating reader needs and the difference is "
         "half a voxel of silent offset.", units="um"),
    Attr("bio:field:spacing", "float3", True,
         "Voxel pitch along each axis. May differ per axis.",
         units="um"),
    Attr("bio:field:values", "float[]", True,
         "The samples, X FASTEST: index = i + nx*(j + ny*k). Stated "
         "because the alternative convention is equally common and a "
         "grid read the other way round looks like a field, not like "
         "an error."),
)

FIELD_ATTRS_BY_NAME: Dict[str, Attr] = {a.name: a for a in FIELD_ATTRS}
REQUIRED_FIELD_ATTRS: Tuple[str, ...] = tuple(
    a.name for a in FIELD_ATTRS if a.required)

#: The geometric carrier.
CARRIER = {
    "prim": "UsdGeom.PointInstancer",
    "positions": "cell centres, um",
    "scales": "cell diameter, um, applied to a prototype authored at "
              "unit diameter (its body spans 1.0 across)",
    "protoIndices": "which prototype each cell draws; prototypes are "
                    "free-form geometry and are not part of this "
                    "vocabulary",
    "invisibleIds": "may be used to hide cells for a cutaway; hidden cells "
                    "are still cells",
}

#: The vasculature carrier (0.4.0). Stock geometry again: a vessel is a
#: curve, so it is a `UsdGeom.BasisCurves`, and any OpenUSD tool tubes
#: it without being told what a capillary is.
VESSEL_CARRIER = {
    "prim": "UsdGeom.BasisCurves",
    "type": "`linear`; a vessel is a polyline, and a writer that needs "
            "a smooth path subdivides it into more points rather than "
            "changing the basis",
    "points": "centreline vertices, um",
    "curveVertexCounts": "vertices per vessel; a straight segment is 2",
    "widths": "LUMEN DIAMETER, um, with `vertex` interpolation -- a "
              "diameter and not a radius, matching `scales` on the cell "
              "carrier, because the two being different would be a trap",
}

#: The field carrier (0.4.0). A `Scope`, deliberately: it is inert, so
#: no renderer tries to draw it and fails. Bio-USD carries a field as
#: DATA -- the grid, its units and its placement -- and says so, rather
#: than claiming to be a volume format. A writer that wants a rendered
#: volume authors a `UsdVol` volume BESIDE this and leaves this one
#: authoritative; resampling is the consumer's choice, not a loss the
#: file quietly took on its behalf.
FIELD_CARRIER = {
    "prim": "UsdGeom.Scope",
    "placement": "`bio:field:origin` and `bio:field:spacing`, in the "
                 "stage's own coordinates; a Scope has no transform, so "
                 "there is no local-versus-world ambiguity to get wrong",
    "data": "`bio:field:values`, one float per voxel, X FASTEST",
    "rendering": "none. This is not a renderable volume and does not "
                 "pretend to be one.",
}


#: Every finding the validator can report, by code: (level, meaning).
#: ``error`` means the stage does not conform; ``warning`` means it does
#: and something is worth knowing. Two codes carry either level: the
#: meaning says which case is which. The framework validators
#: (:mod:`.validators`) report the same codes as CamelCase error names,
#: so a finding is one thing whichever path found it.
VALIDATOR_CODES: Dict[str, Tuple[str, str]] = {
    "stage.open": ("error", "The file could not be opened as a USD stage (exit status 2)."),
    "stage.metersPerUnit": ("error", f"`metersPerUnit` is not `{METERS_PER_UNIT:g}`."),
    "stage.upAxis": ("error", "`upAxis` is not `Y` or `Z`."),
    "layer.version": ("error / warning",
                      "Error: `customLayerData` has no `bio:version`. Warning: it names "
                      "a different major version than this validator."),
    "layer.colourRange": ("warning", "`bio:colourBy` is set without `bio:colourMin`/`Max`."),
    "layer.sample": ("error", "A `bio:sample:*` value is empty, is not a CURIE from "
                              "that key's ontology, or is a token outside its set."),
    "layer.sampleKey": ("warning", "A `bio:sample:*` key is not in the vocabulary "
                                   "(a typo, or a private extension)."),
    "carrier.none": ("error", "No PointInstancer is a cell population."),
    "carrier.protoIndices": ("error", "`protoIndices` has a different length than `positions`."),
    "carrier.prototypes": ("error", "A `protoIndex` is outside the prototypes relationship."),
    "carrier.scales": ("error", "A cell has a non-positive diameter."),
    "carrier.invisibleIds": ("error", "An `invisibleIds` entry is not an instance."),
    "primvar.missing": ("error", "A required primvar is not authored."),
    "primvar.type": ("error", "A primvar has a value type other than the one stated."),
    "primvar.interpolation": ("error", "A primvar does not author `varying` interpolation "
                              "(unauthored, it is `constant` to a reader without the plugin; "
                              "the schema fallback is not the file)."),
    "primvar.length": ("error", "A primvar does not have one value per instance."),
    "primvar.token": ("error", "A token value is outside its allowed set."),
    "primvar.range": ("error", "A numeric value is below its minimum."),
    "primvar.curie": ("error / warning",
                      "Error: an ontology term is not a `CL:`/`NCIT:` CURIE. Warning: no "
                      "cell asserts a term."),
    "primvar.id": ("error", "`bio:cell:id` is not unique within the carrier."),
    "vessel.type": ("error", f"A vasculature carrier is not a "
                    f"`{VESSEL_CARRIER_PRIM_TYPE}`."),
    "vessel.counts": ("error", "`curveVertexCounts` does not sum to the number "
                      "of `points`, or a vessel has fewer than two vertices."),
    "vessel.widths": ("error / warning",
                      "Error: a vessel has a non-positive lumen diameter. "
                      "Warning: `widths` is absent, so a renderer picks its own."),
    "vessel.primvar": ("error", "A per-vessel primvar is missing, has the wrong "
                       "type, is not `uniform`, or does not have one value per "
                       "vessel."),
    "vessel.id": ("error", "`bio:vessel:id` is not unique within the carrier."),
    "field.attr": ("error", "A required `bio:field:*` attribute is not authored, "
                   "or has a value type other than the one stated."),
    "field.length": ("error", "`bio:field:values` does not hold "
                     "`gridSize[0] * gridSize[1] * gridSize[2]` entries."),
    "field.gridSize": ("error", "A `bio:field:gridSize` component is not positive."),
    "field.spacing": ("error", "A `bio:field:spacing` component is not positive."),
    "field.units": ("error", "`bio:field:units` is outside the closed set."),
    "primvar.optional": ("warning", "An optional primvar is not authored."),
    "schema.misapplied": ("error", f"`{API_SCHEMA}` is applied to a prim that is not a "
                          f"`{CARRIER_PRIM_TYPE}`."),
    "schema.notApplied": ("warning", f"A cell population does not apply `{API_SCHEMA}` "
                          "(a 0.1 file; still conforming)."),
    "schema.version": ("warning", f"A versioned `{API_SCHEMA}_<n>` is applied; this validator "
                       f"knows `{API_SCHEMA}` only."),
    "profile.absent": ("warning", "No UsdProfiles claims on the default prim, in a stage written "
                       f"to {CLAIMS_SINCE[0]}.{CLAIMS_SINCE[1]} or later."),
    "profile.unknown": ("warning", "A claim names a `biousd.*` capability or profile this "
                        "version does not declare."),
    "profile.usage": ("warning", "A capability usage is not `hard`, `soft` or `enhancement`."),
    "profile.inconsistent": ("warning", "The claims disagree with the stage's content "
                             "(cells or ontology terms present but not claimed, `biousd.cells` "
                             "not `hard`, or the profile not declared)."),
}


def is_curie(value: str) -> bool:
    """Whether ``value`` is an acceptable ontology term (empty counts)."""
    return value == "" or bool(CURIE_RE.match(value))


def iri_for(curie: str) -> Optional[str]:
    """Expand a CURIE to the IRI it resolves at, or ``None``.

    Reads :data:`ONTOLOGY_PREFIXES`, so it expands a sample's Uberon or
    Mondo term as well as a cell's. That is wider than what
    :func:`is_curie` accepts, and deliberately so: expanding a term is
    not asserting it belongs on a cell.
    """
    if not curie or ":" not in curie:
        return None
    prefix, local = curie.split(":", 1)
    base = ONTOLOGY_PREFIXES.get(prefix)
    return f"{base}{local}" if base else None


def term_prefix(value: str) -> Optional[str]:
    """The ontology prefix of ``value``, or ``None`` if it is not a CURIE."""
    match = TERM_RE.match(value or "")
    return match.group(1) if match else None


def sample_problem(name: str, value: object) -> Optional[str]:
    """Why ``value`` is not a legal value for descriptive key ``name``.

    ``None`` means it is legal. ONE implementation, shared by the writer
    (which refuses) and the validator (which reports), because two
    copies of a rule drift into two rules -- this package already found
    its own writer and schema file disagreeing on an attribute each.
    """
    key = SAMPLE_KEYS_BY_NAME.get(name)
    if key is None:
        return f"{name} is not a Bio-USD descriptive key"
    text = str(value)
    if not text:
        return (f"{name} is empty; omit the key instead. Unlike a per-cell "
                "primvar there is no slot here that has to be filled, so "
                "silence is available and is honest")
    if key.tokens is not None:
        if text not in key.tokens:
            return (f"{name} is {text!r}; must be one of "
                    + ", ".join(repr(t) for t in key.tokens))
        return None
    prefix = term_prefix(text)
    if prefix is None:
        return (f"{name} is {text!r}; must be a CURIE of the form "
                "Prefix:0000001")
    if prefix not in key.prefixes:
        return (f"{name} is {text!r}; its ontology must be one of "
                + ", ".join(key.prefixes))
    return None


def render_spec_markdown() -> str:
    """SPEC.md, rendered from the tables above so it cannot drift."""
    lines = [
        f"# Bio-USD {VERSION} — specification",
        "",
        "Bio-USD is a convention for carrying a population of biological cells "
        "in an OpenUSD stage. It adds no prim types: cells are instances of a "
        "`UsdGeom.PointInstancer`, and their biology is a set of `varying` "
        "primvars on that instancer, one value per instance. Any OpenUSD tool "
        "draws it unmodified; an ontology-aware tool can join it to other data "
        "through the Cell Ontology term each cell may carry. Since 0.2.0 an "
        f"optional codeless API schema, `{API_SCHEMA}`, declares those primvars "
        "to tools that load its plugin; a file is conforming with or without it.",
        "",
        "This file is generated from `vocabulary.py`. Edit that, not this.",
        "",
        "## Stage",
        "",
        f"- `metersPerUnit` must be `{METERS_PER_UNIT:g}`: one stage unit is one micrometre.",
        "- `upAxis` may be `Y` or `Z` and must be declared.",
        "- The root layer's `customLayerData` carries:",
        "",
        "| key | meaning |",
        "|---|---|",
    ]
    for key, meaning in CORE_LAYER_DATA.items():
        lines.append(f"| `{key}` | {meaning} |")
    lines += [
        "",
        "It may also carry the descriptive keys of the next section. No "
        "other `bio:`-prefixed key is defined; a consumer should ignore "
        "one it does not know rather than fail on it.",
        "",
        "## Descriptive metadata (0.6.0)",
        "",
        "What the population is a sample **of**, as opposed to what it "
        "contains. Every key is optional and sits in the root layer's "
        "`customLayerData`: a stage that asserts nothing about its "
        "provenance is conforming, because a writer that does not know "
        "the answer must be able to stay silent instead of guessing, and "
        "a guessed anatomy term is a citation that will be believed. "
        "When a key IS present it must hold a CURIE from the ontologies "
        "listed for it, or the token given; an empty value is an error "
        "rather than a shrug, because omitting the key already says "
        "that.",
        "",
        "The keys are the REQUIRED fields of the Chan Zuckerberg "
        "Initiative's [cross-modality schema 1.0.0]"
        "(https://github.com/chanzuckerberg/data-guidance/blob/main/"
        "standards/cross-modality/1.0.0/schema.md) (status: Approved), so "
        "a Bio-USD stage can be described in the vocabulary their "
        "federated data service indexes on without a translation table. "
        "That schema pairs each term id with a human-readable label it "
        "annotates itself; Bio-USD carries only the term, because a "
        "label is derivable from its CURIE and a derivable value stored "
        "twice is one that goes stale beside a fresh one.",
        "",
        "| key | value | ontologies | cross-modality 1.0.0 |",
        "|---|---|---|---|",
    ]
    for k in SAMPLE_KEYS:
        if k.tokens is not None:
            value = ", ".join(f"`{t}`" for t in k.tokens)
            ontologies = "—"
        else:
            value = "CURIE"
            ontologies = ", ".join(f"`{pfx}`" for pfx in k.prefixes)
        lines.append(f"| `{k.name}` | {value} | {ontologies} "
                     f"| `{k.cross_modality}` |")
    lines += [
        "",
        f"`{SAMPLE_KEYS_BY_NAME['bio:sample:tissueType'].name}` is the one "
        "place Bio-USD departs from that schema. Its closed set there is "
        + ", ".join(f"`{t}`" for t in CZI_TISSUE_TYPES) + ", and none of "
        "those describes a simulated population. `in silico` is this "
        "vocabulary's own value: a stage carrying it is **not** "
        "submittable as cross-modality-conforming until that schema "
        "gains the term. It exists anyway because the alternative is "
        "worse — with no such value a simulated population is "
        "indistinguishable from an unannotated measured one, and a "
        "prediction that cannot be told from a measurement is the "
        "failure this convention exists to prevent.",
        "",
        "Where each ontology resolves:",
        "",
        "| prefix | resolves at |",
        "|---|---|",
    ]
    for prefix in sorted({pfx for k in SAMPLE_KEYS for pfx in k.prefixes}):
        lines.append(f"| `{prefix}` | `{ONTOLOGY_PREFIXES[prefix]}` |")
    lines += [
        "",
        "## Carrier",
        "",
        f"The carrier is a `{CARRIER['prim']}`. A stage may hold several; each "
        f"that authors `bio:cell:id` or applies `{API_SCHEMA}` is a cell population.",
        "",
        "| attribute | meaning |",
        "|---|---|",
    ]
    for key in ("positions", "scales", "protoIndices", "invisibleIds"):
        lines.append(f"| `{key}` | {CARRIER[key]} |")
    lines += [
        "",
        "## Per-cell primvars",
        "",
        "All are `varying` (one value per instance) and must have exactly as "
        "many values as there are positions. **Required** means required for "
        "conformance; every other primvar is optional but, when present, must "
        "have the type and values given here.",
        "",
        "| name | type | required | units | allowed values | meaning |",
        "|---|---|---|---|---|---|",
    ]
    for p in CELL_PRIMVARS:
        allowed = ", ".join(f"`{t}`" for t in p.tokens) if p.tokens else (
            "CURIE `CL:…` or `NCIT:…`, or empty" if p.name == "bio:cell:ontologyTerm"
            else (f"≥ {p.minimum:g}" if p.minimum is not None else "—"))
        lines.append(
            f"| `{p.name}` | `{p.usd_type}` | {'**yes**' if p.required else 'no'} "
            f"| {p.units or '—'} | {allowed} | {p.description} |")
    lines += [
        "",
        "## Vasculature (0.4.0)",
        "",
        f"The carrier is a `{VESSEL_CARRIER['prim']}`. A stage may hold several; "
        f"each that authors `bio:vessel:id` or applies `{VESSEL_API_SCHEMA}` is a "
        "vasculature carrier. It is optional: a stage with cells and no vessels "
        "is conforming, and so is a stage with vessels and no cells.",
        "",
        "| attribute | meaning |",
        "|---|---|",
    ]
    for key in ("type", "points", "curveVertexCounts", "widths"):
        lines.append(f"| `{key}` | {VESSEL_CARRIER[key]} |")
    lines += [
        "",
        "Per-vessel primvars are **`uniform`** -- one value per curve, not per "
        "vertex. That is the difference from the cell carrier, where every "
        "primvar is `varying`, and it is silent when wrong: a reader without the "
        "schema sees `constant` and a renderer paints every vessel with the "
        "first one's values.",
        "",
        "| name | type | required | units | allowed values | meaning |",
        "|---|---|---|---|---|---|",
    ]
    for p in VESSEL_PRIMVARS:
        allowed = (", ".join(f"`{t}`" for t in p.tokens) if p.tokens
                   else (f"≥ {p.minimum:g}" if p.minimum is not None else "—"))
        lines.append(
            f"| `{p.name}` | `{p.usd_type}` | {'**yes**' if p.required else 'no'} "
            f"| {p.units or '—'} | {allowed} | {p.description} |")
    lines += [
        "",
        "## Sampled fields (0.4.0)",
        "",
        f"The carrier is a `{FIELD_CARRIER['prim']}` -- inert, so no renderer "
        "tries to draw it and fails. Bio-USD carries a field as **data** and "
        "says so: the grid, its units and its placement. " + FIELD_CARRIER['rendering'],
        "A writer that wants a rendered volume authors a `UsdVol` volume beside "
        "this one and leaves this one authoritative; resampling is the "
        "consumer's choice, not a loss the file took on its behalf.",
        "",
        "A prim is a field when it authors `bio:field:name` or applies "
        f"`{FIELD_API_SCHEMA}`. These are **attributes, not primvars**: a field "
        "is not a per-element property of a geometric prim.",
        "",
        "Two conventions decide whether the numbers mean anything, so both are "
        "stated rather than left to convention:",
        "",
        "- **`bio:field:values` is X FASTEST**: `index = i + nx*(j + ny*k)`. The "
        "other convention is equally common, and a grid read the wrong way round "
        "looks like a field rather than like an error. (In numpy this is "
        "`ravel(order=\"F\")` on an `(nx, ny, nz)` array -- *not* the default.)",
        "- **`bio:field:origin` is the CENTRE of voxel (0,0,0)**, not its corner. "
        "The centre is what an interpolating reader needs, and the difference is "
        "half a voxel of silent offset.",
        "",
        "| name | type | required | units | allowed values | meaning |",
        "|---|---|---|---|---|---|",
    ]
    for a in FIELD_ATTRS:
        allowed = ", ".join(f"`{t}`" for t in a.tokens) if a.tokens else "—"
        lines.append(
            f"| `{a.name}` | `{a.usd_type}` | {'**yes**' if a.required else 'no'} "
            f"| {a.units or '—'} | {allowed} | {a.description} |")
    lines += [
        "",
        "## Ontology terms",
        "",
        "`bio:cell:ontologyTerm` is a CURIE from one of these prefixes, "
        "resolved by exact label match against the ontology and never by "
        "fuzzy search (a fuzzy match returns a wrong tissue with the same "
        "confidence as a right one). An empty value means the identity is not "
        "asserted.",
        "",
        "| prefix | resolves at |",
        "|---|---|",
    ]
    for prefix, base in CURIE_PREFIXES.items():
        lines.append(f"| `{prefix}` | `{base}` |")
    lines += [
        "",
        "## API schema (optional)",
        "",
        f"`{API_SCHEMA}` is a codeless applied API schema, shipped as the plugin "
        f"`{LIBRARY_NAME}` (`plugin/plugInfo.json` + `plugin/generatedSchema.usda`, "
        "generated from this vocabulary by `python -m biousd.build_plugin`). It "
        "declares every primvar above on the carrier with its type, allowed "
        "tokens, documentation and `varying` interpolation, so a tool that "
        "loads the plugin can show what a cell population is without reading "
        "this document.",
        "",
        f"- Identifier `{API_SCHEMA}`; single-apply; declared for "
        f"`{CARRIER_PRIM_TYPE}` only. USD treats `apiSchemaCanOnlyApplyTo` as "
        "advisory (`CanApplyAPI` says no, `ApplyAPI` applies anyway); this "
        "validator enforces it (`schema.misapplied`).",
        "- **Optional.** A stage without `apiSchemas` is still conforming "
        "(`schema.notApplied` is a warning). A stage with it opens in any "
        "OpenUSD tool whether or not the plugin is installed, because a writer "
        "still authors every primvar with its type and interpolation "
        "explicitly; the schema adds documentation and fallbacks, never data.",
        f"- A writer applies it with `prim.AddAppliedSchema(\"{API_SCHEMA}\")`, "
        "which needs no plugin.",
        f"- Versioning: an incompatible change ships as `{API_SCHEMA}_1` (USD "
        "schema-family versioning), independent of the vocabulary version "
        f"above. This version knows `{API_SCHEMA}` only and warns on any other "
        "(`schema.version`).",
        "- Registration: `import biousd` registers the plugin, or set "
        "`PXR_PLUGINPATH_NAME` to `biousd.plugin_path()` (the schema and the "
        "profiles; the framework validators below are registered separately). "
        "Either must happen before the process first builds its schema "
        "registry, which the first stage opened does; a plugin registered "
        "later is silently unknown.",
        "",
        "## Profiles (OpenUSD 26.08 and later)",
        "",
        "The same `plugInfo.json` declares UsdProfiles capabilities, with "
        f"`{CAPABILITY_ROOT}` as the root:",
        "",
        "| capability | meaning |",
        "|---|---|",
        f"| `{CAPABILITY_BIOUSD}` | A Bio-USD stage. |",
        f"| `{CAPABILITY_CELLS}` | A cell population: the carrier and the required "
        f"primvars. Implied by `{API_SCHEMA}` (`impliesCapabilities`). |",
        f"| `{CAPABILITY_ONTOLOGY}` | `bio:cell:ontologyTerm` resolved against the "
        "Cell Ontology / NCI Thesaurus. |",
        f"| `{PROFILE_V1}` | The profile: `{CAPABILITY_CELLS}` and "
        f"`{CAPABILITY_ONTOLOGY}`. |",
        "",
        "A writer records claims on the default prim through "
        "`UsdProfilesClaimsAPI`: `apiSchemas = [\"ClaimsAPI\"]` and a "
        "`profilesInfo` dictionary in the prim's `customData` with "
        f"`capabilityUsages` (`{CAPABILITY_CELLS}` = `hard`, "
        f"`{CAPABILITY_ONTOLOGY}` = `enhancement` when terms are asserted) and "
        f"`profileCompatibility` (`{PROFILE_V1}` = `[]`, an empty exception "
        "list). A writer on any OpenUSD version authors that by hand "
        "(`biousd.profiles.write_claims`); a reader on 26.08 or later asks "
        f"`ClaimsAPI.IsCompatibleWith(\"{PROFILE_V1}\")`. Claims are optional; "
        "the validator checks them for consistency with the stage (`profile.*`, "
        "warnings only).",
        "",
        "## Conformance",
        "",
        "A stage conforms when it opens, declares the stage metadata above, "
        "holds at least one carrier with the required primvars, every present "
        "primvar has the stated type and `varying` interpolation and as many "
        "values as positions, every token is in its allowed set, every "
        "ontology term is a well-formed CURIE or empty, `bio:cell:id` is "
        f"unique within the carrier, and `{API_SCHEMA}`, where applied, is "
        f"applied to a `{CARRIER_PRIM_TYPE}`. A carrier is a cell population when "
        f"it authors `bio:cell:id` or applies `{API_SCHEMA}`. "
        "`python -m biousd.validate <file>` checks exactly this and nothing "
        "else; exit status 0 conforms, 1 does not, 2 could not be read.",
        "",
        "### Validator findings",
        "",
        "| code | level | meaning |",
        "|---|---|---|",
    ]
    for code, (level, meaning) in VALIDATOR_CODES.items():
        lines.append(f"| `{code}` | {level} | {meaning} |")
    lines += [
        "",
        "`biousd-check` runs the same checks after OpenUSD's own validation "
        "framework, in one report with one exit status. On usd-core 26.05 or "
        "later the checks also register with that framework as "
        "`biousdValidators:StageMetadata` and `biousdValidators:CellPopulation` "
        "(suite `biousdValidators:BioUSDSuite`) -- `import biousd` or "
        "`biousd.register_validators()` does it -- where a framework client "
        "(measured as a `ValidationContext` over every registered validator, "
        "the selection `usdchecker --useNewValidationFramework` makes) runs "
        "them on a Bio-USD stage and gets no finding from them on any other "
        "stage; earlier wheels have no Python registration API, so there the "
        "checks run standalone only and nothing is advertised.",
        "",
        "## What this is not",
        "",
        "Not a schema of prim types: the API schema is applied to an existing "
        "`PointInstancer`, is optional, and nothing here needs it. Not a "
        "simulation format: it says what cells are and where, not how they got "
        "there. Not a rival to MultiCellDS, the community standard for "
        "multicellular data: a MultiCellDS digital snapshot's cell positions, "
        "cycle phase, volume and cell type map onto the primvars above, and the "
        "ontology term is the join between the two.",
        "",
    ]
    return "\n".join(lines)
