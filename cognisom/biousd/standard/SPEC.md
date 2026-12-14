# Bio-USD 0.6.0 — specification

Bio-USD is a convention for carrying a population of biological cells in an OpenUSD stage. It adds no prim types: cells are instances of a `UsdGeom.PointInstancer`, and their biology is a set of `varying` primvars on that instancer, one value per instance. Any OpenUSD tool draws it unmodified; an ontology-aware tool can join it to other data through the Cell Ontology term each cell may carry. Since 0.2.0 an optional codeless API schema, `BioCellAPI`, declares those primvars to tools that load its plugin; a file is conforming with or without it.

This file is generated from `vocabulary.py`. Edit that, not this.

## Stage

- `metersPerUnit` must be `1e-06`: one stage unit is one micrometre.
- `upAxis` may be `Y` or `Z` and must be declared.
- The root layer's `customLayerData` carries:

| key | meaning |
|---|---|
| `bio:version` | The vocabulary version the stage was written to. Required. |
| `bio:colourBy` | Name of the per-cell field driving displayColor, if one is. |
| `bio:colourMin` | Lower end of the colour ramp, in that field's units. |
| `bio:colourMax` | Upper end of the colour ramp, in that field's units. |

It may also carry the descriptive keys of the next section. No other `bio:`-prefixed key is defined; a consumer should ignore one it does not know rather than fail on it.

## Descriptive metadata (0.6.0)

What the population is a sample **of**, as opposed to what it contains. Every key is optional and sits in the root layer's `customLayerData`: a stage that asserts nothing about its provenance is conforming, because a writer that does not know the answer must be able to stay silent instead of guessing, and a guessed anatomy term is a citation that will be believed. When a key IS present it must hold a CURIE from the ontologies listed for it, or the token given; an empty value is an error rather than a shrug, because omitting the key already says that.

The keys are the REQUIRED fields of the Chan Zuckerberg Initiative's [cross-modality schema 1.0.0](https://github.com/chanzuckerberg/data-guidance/blob/main/standards/cross-modality/1.0.0/schema.md) (status: Approved), so a Bio-USD stage can be described in the vocabulary their federated data service indexes on without a translation table. That schema pairs each term id with a human-readable label it annotates itself; Bio-USD carries only the term, because a label is derivable from its CURIE and a derivable value stored twice is one that goes stale beside a fresh one.

| key | value | ontologies | cross-modality 1.0.0 |
|---|---|---|---|
| `bio:sample:organismTerm` | CURIE | `NCBITaxon` | `organism_ontology_term_id` |
| `bio:sample:tissueTerm` | CURIE | `UBERON` | `tissue_ontology_term_id` |
| `bio:sample:tissueType` | `tissue`, `organoid`, `cell culture`, `in silico` | — | `tissue_type` |
| `bio:sample:diseaseTerm` | CURIE | `MONDO`, `PATO` | `disease_ontology_term_id` |
| `bio:sample:developmentStageTerm` | CURIE | `HsapDv`, `MmusDv`, `ZFS`, `WBls`, `FBdv` | `development_stage_ontology_term_id` |
| `bio:sample:assayTerm` | CURIE | `EFO` | `assay_ontology_term_id` |

`bio:sample:tissueType` is the one place Bio-USD departs from that schema. Its closed set there is `tissue`, `organoid`, `cell culture`, and none of those describes a simulated population. `in silico` is this vocabulary's own value: a stage carrying it is **not** submittable as cross-modality-conforming until that schema gains the term. It exists anyway because the alternative is worse — with no such value a simulated population is indistinguishable from an unannotated measured one, and a prediction that cannot be told from a measurement is the failure this convention exists to prevent.

Where each ontology resolves:

| prefix | resolves at |
|---|---|
| `EFO` | `http://www.ebi.ac.uk/efo/EFO_` |
| `FBdv` | `http://purl.obolibrary.org/obo/FBdv_` |
| `HsapDv` | `http://purl.obolibrary.org/obo/HsapDv_` |
| `MONDO` | `http://purl.obolibrary.org/obo/MONDO_` |
| `MmusDv` | `http://purl.obolibrary.org/obo/MmusDv_` |
| `NCBITaxon` | `http://purl.obolibrary.org/obo/NCBITaxon_` |
| `PATO` | `http://purl.obolibrary.org/obo/PATO_` |
| `UBERON` | `http://purl.obolibrary.org/obo/UBERON_` |
| `WBls` | `http://purl.obolibrary.org/obo/WBls_` |
| `ZFS` | `http://purl.obolibrary.org/obo/ZFS_` |

## Carrier

The carrier is a `UsdGeom.PointInstancer`. A stage may hold several; each that authors `bio:cell:id` or applies `BioCellAPI` is a cell population.

| attribute | meaning |
|---|---|
| `positions` | cell centres, um |
| `scales` | cell diameter, um, applied to a prototype authored at unit diameter (its body spans 1.0 across) |
| `protoIndices` | which prototype each cell draws; prototypes are free-form geometry and are not part of this vocabulary |
| `invisibleIds` | may be used to hide cells for a cutaway; hidden cells are still cells |

## Per-cell primvars

All are `varying` (one value per instance) and must have exactly as many values as there are positions. **Required** means required for conformance; every other primvar is optional but, when present, must have the type and values given here.

| name | type | required | units | allowed values | meaning |
|---|---|---|---|---|---|
| `bio:cell:id` | `int[]` | **yes** | — | — | Stable identifier, unique within the stage. |
| `bio:cell:type` | `token[]` | **yes** | — | `normal`, `cancer`, `immune`, `stromal`, `endothelial`, `basal`, `luminal`, `neuroendocrine`, `stem`, `fibroblast` | Coarse lineage, for a consumer that has only the token. |
| `bio:cell:ontologyTerm` | `token[]` | no | — | CURIE `CL:…` or `NCIT:…`, or empty | Cell Ontology (CL) or NCI Thesaurus (NCIT) CURIE naming the cell's identity; empty when not asserted. |
| `bio:cell:phase` | `token[]` | no | — | `G0`, `G1`, `S`, `G2`, `M` | Cell-cycle phase. |
| `bio:cell:age` | `float[]` | no | h | ≥ 0 | Time since the cell's last division. |
| `bio:cell:alive` | `bool[]` | no | — | — | Viability. A dead cell may be kept in the stage for an animation; a consumer that counts cells should check it. |
| `bio:cell:volume` | `float[]` | no | — | ≥ 0 | Volume relative to the type's resting volume (1.0 = resting). The instance scale carries the absolute diameter in um. |
| `bio:cell:oxygen` | `float[]` | no | mmHg | ≥ 0 | Partial pressure of oxygen at the cell. Arterial blood is about 100, normoxic tissue 40-60, hypoxic below about 10, anoxic below about 0.1. Absent, not 0.0, when the engine does not model oxygen. |
| `bio:cell:mhc1` | `float[]` | no | — | ≥ 0 | Surface MHC class I relative to this cell type's unperturbed level (1.0 = unperturbed, 0.0 = none on the surface). The SURFACE level, not the transcript: under hypoxia the two move in OPPOSITE directions -- class I mRNA rises while the protein is degraded -- so only the surface says what a cytotoxic T cell can see. Absent, not 1.0, when unmodelled. |
| `bio:cell:peptide` | `token[]` | no | — | — | The peptide whose presentation this cell is reported for, as a bare amino-acid sequence in one-letter code. The empty token means this cell presents none of it -- which is a measurement, not missing data, because a cell without the variant cannot display the neoantigen. A stage may report only one peptide per population; to carry several, author one population per peptide. |
| `bio:cell:peptideOccupancy` | `float[]` | no | — | ≥ 0 | Share of this cell's surface MHC class I carrying the peptide named in bio:cell:peptide (1.0 = every molecule, 0.0 = none). Together with bio:cell:mhc1 this is what a T cell specific for that peptide can actually see: the two multiply, so a cell may be invisible either by losing class I from its surface or by loading little of this peptide onto what remains, and the pair distinguishes those. Absent, not 1.0, when unmodelled. |

## Vasculature (0.4.0)

The carrier is a `UsdGeom.BasisCurves`. A stage may hold several; each that authors `bio:vessel:id` or applies `BioVesselAPI` is a vasculature carrier. It is optional: a stage with cells and no vessels is conforming, and so is a stage with vessels and no cells.

| attribute | meaning |
|---|---|
| `type` | `linear`; a vessel is a polyline, and a writer that needs a smooth path subdivides it into more points rather than changing the basis |
| `points` | centreline vertices, um |
| `curveVertexCounts` | vertices per vessel; a straight segment is 2 |
| `widths` | LUMEN DIAMETER, um, with `vertex` interpolation -- a diameter and not a radius, matching `scales` on the cell carrier, because the two being different would be a trap |

Per-vessel primvars are **`uniform`** -- one value per curve, not per vertex. That is the difference from the cell carrier, where every primvar is `varying`, and it is silent when wrong: a reader without the schema sees `constant` and a renderer paints every vessel with the first one's values.

| name | type | required | units | allowed values | meaning |
|---|---|---|---|---|---|
| `bio:vessel:id` | `int[]` | **yes** | — | — | Stable identifier, unique within the carrier. |
| `bio:vessel:type` | `token[]` | **yes** | — | `capillary`, `arteriole`, `venule`, `sinusoid`, `lymphatic` | Vessel lineage. |
| `bio:vessel:oxygen` | `float[]` | no | mmHg | ≥ 0 | Partial pressure of oxygen IN THE LUMEN -- the value the vessel supplies to the tissue, not what the tissue around it has reached. Arterial blood is about 100, a capillary 60-100, a venule 30-40. Same unit as bio:cell:oxygen, and for the same reason. |
| `bio:vessel:flow` | `float[]` | no | mm/s | ≥ 0 | Centreline flow velocity. A perfused capillary runs at roughly 0.5-1; zero means a vessel that is present and carrying nothing, which is a tumour-vasculature state and not the same as a vessel that is absent. |
| `bio:vessel:exchangeRadius` | `float[]` | no | um | ≥ 0 | Krogh radius: the radial distance over which this vessel supplies tissue. A consumer can draw the supplied territory from this without re-deriving it. |

## Sampled fields (0.4.0)

The carrier is a `UsdGeom.Scope` -- inert, so no renderer tries to draw it and fails. Bio-USD carries a field as **data** and says so: the grid, its units and its placement. none. This is not a renderable volume and does not pretend to be one.
A writer that wants a rendered volume authors a `UsdVol` volume beside this one and leaves this one authoritative; resampling is the consumer's choice, not a loss the file took on its behalf.

A prim is a field when it authors `bio:field:name` or applies `BioFieldAPI`. These are **attributes, not primvars**: a field is not a per-element property of a geometric prim.

Two conventions decide whether the numbers mean anything, so both are stated rather than left to convention:

- **`bio:field:values` is X FASTEST**: `index = i + nx*(j + ny*k)`. The other convention is equally common, and a grid read the wrong way round looks like a field rather than like an error. (In numpy this is `ravel(order="F")` on an `(nx, ny, nz)` array -- *not* the default.)
- **`bio:field:origin` is the CENTRE of voxel (0,0,0)**, not its corner. The centre is what an interpolating reader needs, and the difference is half a voxel of silent offset.

| name | type | required | units | allowed values | meaning |
|---|---|---|---|---|---|
| `bio:field:name` | `token` | **yes** | — | — | What the field is a concentration of: a solute, a gas or a signal. Free, because a vocabulary of every biological species is not a thing this standard can close. |
| `bio:field:units` | `token` | **yes** | — | `mmHg`, `mM`, `uM`, `nM`, `pM`, `ng/mL`, `dimensionless` | Unit of every value. A closed set: see FIELD_UNITS. |
| `bio:field:gridSize` | `int3` | **yes** | — | — | Voxel counts (nx, ny, nz). `values` must hold exactly nx*ny*nz entries. |
| `bio:field:origin` | `float3` | **yes** | um | — | THE CENTRE of voxel (0, 0, 0), in the stage's own coordinates. The centre and not the corner, because that is what an interpolating reader needs and the difference is half a voxel of silent offset. |
| `bio:field:spacing` | `float3` | **yes** | um | — | Voxel pitch along each axis. May differ per axis. |
| `bio:field:values` | `float[]` | **yes** | — | — | The samples, X FASTEST: index = i + nx*(j + ny*k). Stated because the alternative convention is equally common and a grid read the other way round looks like a field, not like an error. |

## Ontology terms

`bio:cell:ontologyTerm` is a CURIE from one of these prefixes, resolved by exact label match against the ontology and never by fuzzy search (a fuzzy match returns a wrong tissue with the same confidence as a right one). An empty value means the identity is not asserted.

| prefix | resolves at |
|---|---|
| `CL` | `http://purl.obolibrary.org/obo/CL_` |
| `NCIT` | `http://purl.obolibrary.org/obo/NCIT_` |

## API schema (optional)

`BioCellAPI` is a codeless applied API schema, shipped as the plugin `bioUsd` (`plugin/plugInfo.json` + `plugin/generatedSchema.usda`, generated from this vocabulary by `python -m biousd.build_plugin`). It declares every primvar above on the carrier with its type, allowed tokens, documentation and `varying` interpolation, so a tool that loads the plugin can show what a cell population is without reading this document.

- Identifier `BioCellAPI`; single-apply; declared for `PointInstancer` only. USD treats `apiSchemaCanOnlyApplyTo` as advisory (`CanApplyAPI` says no, `ApplyAPI` applies anyway); this validator enforces it (`schema.misapplied`).
- **Optional.** A stage without `apiSchemas` is still conforming (`schema.notApplied` is a warning). A stage with it opens in any OpenUSD tool whether or not the plugin is installed, because a writer still authors every primvar with its type and interpolation explicitly; the schema adds documentation and fallbacks, never data.
- A writer applies it with `prim.AddAppliedSchema("BioCellAPI")`, which needs no plugin.
- Versioning: an incompatible change ships as `BioCellAPI_1` (USD schema-family versioning), independent of the vocabulary version above. This version knows `BioCellAPI` only and warns on any other (`schema.version`).
- Registration: `import biousd` registers the plugin, or set `PXR_PLUGINPATH_NAME` to `biousd.plugin_path()` (the schema and the profiles; the framework validators below are registered separately). Either must happen before the process first builds its schema registry, which the first stage opened does; a plugin registered later is silently unknown.

## Profiles (OpenUSD 26.08 and later)

The same `plugInfo.json` declares UsdProfiles capabilities, with `usd` as the root:

| capability | meaning |
|---|---|
| `biousd` | A Bio-USD stage. |
| `biousd.cells` | A cell population: the carrier and the required primvars. Implied by `BioCellAPI` (`impliesCapabilities`). |
| `biousd.ontology` | `bio:cell:ontologyTerm` resolved against the Cell Ontology / NCI Thesaurus. |
| `biousd.profile_v1` | The profile: `biousd.cells` and `biousd.ontology`. |

A writer records claims on the default prim through `UsdProfilesClaimsAPI`: `apiSchemas = ["ClaimsAPI"]` and a `profilesInfo` dictionary in the prim's `customData` with `capabilityUsages` (`biousd.cells` = `hard`, `biousd.ontology` = `enhancement` when terms are asserted) and `profileCompatibility` (`biousd.profile_v1` = `[]`, an empty exception list). A writer on any OpenUSD version authors that by hand (`biousd.profiles.write_claims`); a reader on 26.08 or later asks `ClaimsAPI.IsCompatibleWith("biousd.profile_v1")`. Claims are optional; the validator checks them for consistency with the stage (`profile.*`, warnings only).

## Conformance

A stage conforms when it opens, declares the stage metadata above, holds at least one carrier with the required primvars, every present primvar has the stated type and `varying` interpolation and as many values as positions, every token is in its allowed set, every ontology term is a well-formed CURIE or empty, `bio:cell:id` is unique within the carrier, and `BioCellAPI`, where applied, is applied to a `PointInstancer`. A carrier is a cell population when it authors `bio:cell:id` or applies `BioCellAPI`. `python -m biousd.validate <file>` checks exactly this and nothing else; exit status 0 conforms, 1 does not, 2 could not be read.

### Validator findings

| code | level | meaning |
|---|---|---|
| `stage.open` | error | The file could not be opened as a USD stage (exit status 2). |
| `stage.metersPerUnit` | error | `metersPerUnit` is not `1e-06`. |
| `stage.upAxis` | error | `upAxis` is not `Y` or `Z`. |
| `layer.version` | error / warning | Error: `customLayerData` has no `bio:version`. Warning: it names a different major version than this validator. |
| `layer.colourRange` | warning | `bio:colourBy` is set without `bio:colourMin`/`Max`. |
| `layer.sample` | error | A `bio:sample:*` value is empty, is not a CURIE from that key's ontology, or is a token outside its set. |
| `layer.sampleKey` | warning | A `bio:sample:*` key is not in the vocabulary (a typo, or a private extension). |
| `carrier.none` | error | No PointInstancer is a cell population. |
| `carrier.protoIndices` | error | `protoIndices` has a different length than `positions`. |
| `carrier.prototypes` | error | A `protoIndex` is outside the prototypes relationship. |
| `carrier.scales` | error | A cell has a non-positive diameter. |
| `carrier.invisibleIds` | error | An `invisibleIds` entry is not an instance. |
| `primvar.missing` | error | A required primvar is not authored. |
| `primvar.type` | error | A primvar has a value type other than the one stated. |
| `primvar.interpolation` | error | A primvar does not author `varying` interpolation (unauthored, it is `constant` to a reader without the plugin; the schema fallback is not the file). |
| `primvar.length` | error | A primvar does not have one value per instance. |
| `primvar.token` | error | A token value is outside its allowed set. |
| `primvar.range` | error | A numeric value is below its minimum. |
| `primvar.curie` | error / warning | Error: an ontology term is not a `CL:`/`NCIT:` CURIE. Warning: no cell asserts a term. |
| `primvar.id` | error | `bio:cell:id` is not unique within the carrier. |
| `vessel.type` | error | A vasculature carrier is not a `BasisCurves`. |
| `vessel.counts` | error | `curveVertexCounts` does not sum to the number of `points`, or a vessel has fewer than two vertices. |
| `vessel.widths` | error / warning | Error: a vessel has a non-positive lumen diameter. Warning: `widths` is absent, so a renderer picks its own. |
| `vessel.primvar` | error | A per-vessel primvar is missing, has the wrong type, is not `uniform`, or does not have one value per vessel. |
| `vessel.id` | error | `bio:vessel:id` is not unique within the carrier. |
| `field.attr` | error | A required `bio:field:*` attribute is not authored, or has a value type other than the one stated. |
| `field.length` | error | `bio:field:values` does not hold `gridSize[0] * gridSize[1] * gridSize[2]` entries. |
| `field.gridSize` | error | A `bio:field:gridSize` component is not positive. |
| `field.spacing` | error | A `bio:field:spacing` component is not positive. |
| `field.units` | error | `bio:field:units` is outside the closed set. |
| `primvar.optional` | warning | An optional primvar is not authored. |
| `schema.misapplied` | error | `BioCellAPI` is applied to a prim that is not a `PointInstancer`. |
| `schema.notApplied` | warning | A cell population does not apply `BioCellAPI` (a 0.1 file; still conforming). |
| `schema.version` | warning | A versioned `BioCellAPI_<n>` is applied; this validator knows `BioCellAPI` only. |
| `profile.absent` | warning | No UsdProfiles claims on the default prim, in a stage written to 0.2 or later. |
| `profile.unknown` | warning | A claim names a `biousd.*` capability or profile this version does not declare. |
| `profile.usage` | warning | A capability usage is not `hard`, `soft` or `enhancement`. |
| `profile.inconsistent` | warning | The claims disagree with the stage's content (cells or ontology terms present but not claimed, `biousd.cells` not `hard`, or the profile not declared). |

`biousd-check` runs the same checks after OpenUSD's own validation framework, in one report with one exit status. On usd-core 26.05 or later the checks also register with that framework as `biousdValidators:StageMetadata` and `biousdValidators:CellPopulation` (suite `biousdValidators:BioUSDSuite`) -- `import biousd` or `biousd.register_validators()` does it -- where a framework client (measured as a `ValidationContext` over every registered validator, the selection `usdchecker --useNewValidationFramework` makes) runs them on a Bio-USD stage and gets no finding from them on any other stage; earlier wheels have no Python registration API, so there the checks run standalone only and nothing is advertised.

## What this is not

Not a schema of prim types: the API schema is applied to an existing `PointInstancer`, is optional, and nothing here needs it. Not a simulation format: it says what cells are and where, not how they got there. Not a rival to MultiCellDS, the community standard for multicellular data: a MultiCellDS digital snapshot's cell positions, cycle phase, volume and cell type map onto the primvars above, and the ontology term is the join between the two.
