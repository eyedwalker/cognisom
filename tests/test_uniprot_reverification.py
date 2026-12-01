"""Every UniProt-cited value in the library, re-checked against its record.

``test_uniprot_sourcing`` checks that the sourcing module behaves correctly on
fixture records. This file asks a different and harder question about the
values it already wrote: **does UniProt still say what the library says it
says?** A value whose citation nobody re-reads is labelled, not checked, and
the distance between those two words is the whole subject here.

The library holds 1,531 provenanced values. 758 are evidence-grade and 319 of
those carry an identifier a machine can re-fetch -- 267 UniProt accessions and
52 BioNumbers records. Before this file only the BioNumbers 52 were re-fetched
nightly, and only a sample of twelve of them, so 267 values with a verified
accession, a deterministic value and an adapter already written sat unchecked.

**What makes these values checkable at all is that they are not opinions.**
``sequence_length_aa`` is the length of a named span of a named record, and
``molecular_weight_kda`` is that span's sequence run through a fixed table of
residue masses. Both recompute exactly. So a disagreement here is never a
matter of judgement, which is what lets this file fail rather than warn.

Three claim shapes are stored, and all three are re-verified:

- **246 values from the automated pass.** ``conditions`` names the accession,
  the chain description and, where the product is not the whole translation,
  the residue span: ``UniProt P01133, Epidermal growth factor, residues
  971-1023 of 1207; mature chain, not the translated precursor``. The span is
  the claim, so the span is what gets checked.
- **20 derived diffusion coefficients.** Verified by arithmetic over the mass
  they were derived from, which the live test verifies -- see
  ``test_every_derived_diffusion_is_its_own_mass_through_stokes_einstein``.
  A derivation needs no round trip of its own; it needs its input checked.
- **1 hand-curated value.** Fas ligand, where the module refused to choose
  among four declared chains and a human chose the membrane form. Its claim
  lives in ``source`` -- ``full translation product (281 aa)`` -- and is
  re-verifiable in that different shape, so it is checked in that shape
  rather than excused.

And 137 stored accessions are confirmed to still name the gene they were
resolved from, which is the check against the failure the sourcing module
exists to avoid: a real citation attached to the wrong molecule. That one is
free, because ``FIELDS`` now requests ``gene_names``.

**UNREACHABLE IS NOT WRONG, and neither is a server fault.** A read timeout
says nothing about whether a stored value still matches its record, so it
must not produce the verdict that a real drift produces. This file draws that
line more finely than ``test_bionumbers_curation`` does, which catches every
``RequestException`` as a skip: here only a connection failure, a timeout or a
5xx becomes a skip. **A 404 is a hard failure** -- a cited record that no
longer exists is exactly the finding a re-verification pass is for, and
swallowing it as "unreachable" would hide the one thing worth being told.
"""
from __future__ import annotations

import math
import re
import time
from typing import Dict, List, NamedTuple, Optional, Tuple

import pytest

from cognisom.library.parameters import (
    Provenance, get_parameter, iter_parameters,
)
from cognisom.library.uniprot_sourcing import (
    SourcingRefused, diffusion_in_water_m2_s, mature_chain, sequence_mass_da,
)

#: Host these tests reach, named in the skip so a skipped nightly says where
#: it could not get to.
HOST = "rest.uniprot.org"

#: Seconds between record fetches. 123 records at this pace is under a
#: minute, and UniProt's REST service is a public bulk endpoint, but there is
#: no reason to ask for them as fast as the socket allows.
PAUSE = 0.05

#: The parameters a UniProt citation may appear on. A UniProt accession on
#: anything else is a value sourced outside this adapter's remit, and the
#: first thing to find out would be what wrote it.
UNIPROT_PARAMETERS = {
    "sequence_length_aa", "molecular_weight_kda",
    "constant_region_mass_kda", "diffusion_coeff_um2_s",
}

# ── the three claim shapes, parsed ───────────────────────────────────────
#
# A stored value is re-verifiable only because it records WHICH part of
# WHICH record it is. These three patterns are how that is written down, and
# a value matching none of them is unverifiable however good it is --
# `test_every_uniprot_value_makes_a_claim_that_can_be_rechecked` is the test
# that refuses to let one accumulate silently.

CHAIN_CLAIM = re.compile(
    r"^UniProt (?P<accession>[A-Z0-9]+), (?P<description>.+?)"
    r"(?:, residues (?P<start>\d+)-(?P<end>\d+) of (?P<canonical>\d+))?"
    r"; (?P<kind>mature chain, not the translated precursor"
    r"|whole translated sequence)$"
)
DERIVED_MASS = re.compile(r"derived from a mature-chain mass of ([0-9.]+) kDa")
FULL_TRANSLATION = re.compile(r"full translation product \((\d+) aa\)")


class ChainClaim(NamedTuple):
    """What a stored value says about where it came from."""

    accession: str
    description: str
    start: int
    end: int
    canonical: int          # 0 where the claim is the whole translation
    whole: bool

    @property
    def length(self) -> int:
        return self.end - self.start + 1


def parse_chain_claim(conditions: str) -> Optional[ChainClaim]:
    """The span a value claims to be, or None if it makes no such claim."""
    m = CHAIN_CLAIM.match(conditions or "")
    if not m:
        return None
    whole = m.group("kind").startswith("whole")
    if whole:
        # The whole translation: the span is the record's own length, which
        # only the record can supply, so it is left at zero here and filled
        # from the live sequence.
        return ChainClaim(m.group("accession"), m.group("description"),
                          0, 0, 0, True)
    return ChainClaim(m.group("accession"), m.group("description"),
                      int(m.group("start")), int(m.group("end")),
                      int(m.group("canonical")), False)


def parse_derived_mass_kda(conditions: str) -> Optional[float]:
    m = DERIVED_MASS.search(conditions or "")
    return float(m.group(1)) if m else None


def parse_full_translation_aa(source: str) -> Optional[int]:
    m = FULL_TRANSLATION.search(source or "")
    return int(m.group(1)) if m else None


# ── what the library actually holds ──────────────────────────────────────

class Stored(NamedTuple):
    entity: object
    parameter: str
    pv: object
    accession: str


class Claims(NamedTuple):
    """Every UniProt-cited value, partitioned by the shape of its claim."""

    chains: List[Tuple[Stored, ChainClaim]]
    diffusions: List[Stored]
    translations: List[Tuple[Stored, int]]
    unclassified: List[Stored]
    #: ``(accession, gene symbol)`` for every cited accession whose entity
    #: records the symbol it was resolved from. This is the pair that makes
    #: an identity check possible, and it is NOT keyed on the entity's
    #: ``uniprot_id``: that field is written only ``if hasattr``, so 89 of
    #: the 124 entities holding a UniProt-cited value have no accession on
    #: the entity at all. The accession is in the value's citation, which is
    #: where it needs to be; reading identity off ``uniprot_id`` instead
    #: would have silently checked 35 accessions and looked like 123.
    identities: List[Tuple[str, str]]

    @property
    def total(self) -> int:
        return (len(self.chains) + len(self.diffusions)
                + len(self.translations) + len(self.unclassified))

    @property
    def accessions(self) -> List[str]:
        """Distinct accessions needing a fetch, in a stable order."""
        wanted = [s.accession for s, _ in self.chains]
        wanted += [s.accession for s, _ in self.translations]
        return sorted(set(wanted))


@pytest.fixture(scope="module")
def entities():
    import contextlib
    import io
    from cognisom.library.store import EntityStore
    with contextlib.redirect_stdout(io.StringIO()):
        store = EntityStore()
    ids = [r[0] for r in
           store._conn.execute("SELECT entity_id FROM entities").fetchall()]
    return [e for e in (store.get_entity(i) for i in ids) if e]


@pytest.fixture(scope="module")
def claims(entities) -> Claims:
    chains: List[Tuple[Stored, ChainClaim]] = []
    diffusions: List[Stored] = []
    translations: List[Tuple[Stored, int]] = []
    unclassified: List[Stored] = []
    identities: Dict[str, str] = {}
    for entity in entities:
        symbol = (getattr(entity, "gene_symbol", "") or "").strip()
        for name, pv in iter_parameters(entity):
            citation = pv.citation or ""
            if not citation.startswith("UniProt:"):
                continue
            stored = Stored(entity, name, pv, citation.split(":", 1)[1])
            if symbol:
                identities[stored.accession] = symbol
            claim = parse_chain_claim(pv.conditions or "")
            translated = parse_full_translation_aa(pv.source or "")
            if claim is not None:
                chains.append((stored, claim))
            elif parse_derived_mass_kda(pv.conditions or "") is not None:
                diffusions.append(stored)
            elif translated is not None:
                translations.append((stored, translated))
            else:
                unclassified.append(stored)
    return Claims(chains, diffusions, translations, unclassified,
                  sorted(identities.items()))


# ── offline: is the library in a state that CAN be re-verified? ──────────

def test_there_is_enough_here_to_be_worth_a_nightly(claims):
    """The guard against every test below passing vacuously.

    Measured 2026-12-01: 267 values over 123 accessions. The floor is well
    under that because the claim is "the pass ran across the library", not
    "the library holds exactly this many proteins" -- a threshold at the
    measured value would fail on the next entity added or removed and would
    be measuring the library's size rather than this property.
    """
    assert claims.total >= 200, (
        f"only {claims.total} values carry a UniProt citation; the "
        f"re-verification below would be nearly vacuous (267 on 2026-12-01)")
    assert len(claims.accessions) >= 100, (
        f"only {len(claims.accessions)} distinct accessions to re-fetch "
        f"(123 on 2026-12-01)")


def test_every_uniprot_value_makes_a_claim_that_can_be_rechecked(claims):
    """A citation without a checkable claim is a label.

    An accession alone does not make a value verifiable -- a record has many
    numbers in it, and which one this is has to be written down. This is the
    test that stops an unverifiable value accumulating quietly: the three
    shapes above are all that exist, and a fourth has to be given a parser
    and a check here before it can be stored.
    """
    bad = [(s.entity.name, s.parameter, (s.pv.conditions or "")[:70])
           for s in claims.unclassified]
    assert not bad, (
        f"{len(bad)} UniProt-cited values say which record they came from "
        f"but not which part of it, so nothing can be re-checked: {bad[:6]}")


def test_the_parser_reads_both_a_span_and_a_whole_sequence():
    """The parser's own test, so the tests that use it cannot go vacuous.

    If this regex silently stopped matching, every live check below would
    iterate over an empty list and pass. These two literals are the exact
    shapes the sourcing module writes.
    """
    span = parse_chain_claim(
        "UniProt P01133, Epidermal growth factor, residues 971-1023 of 1207; "
        "mature chain, not the translated precursor")
    assert span == ChainClaim("P01133", "Epidermal growth factor",
                              971, 1023, 1207, False)
    assert span.length == 53, "EGF's mature cytokine is 53 residues"

    whole = parse_chain_claim(
        "UniProt Q9BYX4, Interferon-induced helicase C domain-containing "
        "protein 1; whole translated sequence")
    assert whole == ChainClaim(
        "Q9BYX4", "Interferon-induced helicase C domain-containing protein 1",
        0, 0, 0, True)


def test_the_parser_reads_a_description_containing_a_comma():
    """14 of the stored descriptions have a comma in them.

    A parser that split on commas would mis-read the span of every one, and
    would do it quietly -- the accession would still be right.
    """
    claim = parse_chain_claim(
        "UniProt P15692, Vascular endothelial growth factor A, long form, "
        "residues 27-232 of 232; mature chain, not the translated precursor")
    assert claim.description == "Vascular endothelial growth factor A, long form"
    assert (claim.start, claim.end, claim.canonical) == (27, 232, 232)


@pytest.mark.parametrize("conditions", [
    "",
    "type II membrane protein, membrane form",
    "UniProt P01133; something else entirely",
    "P01133, Epidermal growth factor; whole translated sequence",
    "UniProt P01133, Epidermal growth factor, residues 971-1023 of 1207",
])
def test_the_parser_refuses_what_is_not_a_chain_claim(conditions):
    """A parser that matches anything verifies nothing."""
    assert parse_chain_claim(conditions) is None


def test_the_other_two_parsers_read_their_shapes():
    assert parse_derived_mass_kda(
        "dilute aqueous solution at 37 C (water viscosity 0.6913 mPa.s); "
        "derived from a mature-chain mass of 6.22 kDa giving a hydrodynamic "
        "radius of 1.58 nm.") == pytest.approx(6.22)
    assert parse_derived_mass_kda("no mass here") is None
    assert parse_full_translation_aa(
        "UniProt P48023, full translation product (281 aa)") == 281
    assert parse_full_translation_aa(
        "UniProt Knowledgebase, reviewed (Swiss-Prot)") is None


def test_a_span_claim_is_internally_consistent(claims):
    """Before asking UniProt anything: does the claim make sense on its own?"""
    for stored, claim in claims.chains:
        if claim.whole:
            continue
        assert 1 <= claim.start <= claim.end <= claim.canonical, (
            f"{stored.entity.name} {stored.parameter} claims residues "
            f"{claim.start}-{claim.end} of {claim.canonical}")


def test_the_claimed_accession_is_the_cited_accession(claims):
    """Two places record the accession, and they must not disagree."""
    for stored, claim in claims.chains:
        assert claim.accession == stored.accession, (
            f"{stored.entity.name} {stored.parameter} cites "
            f"{stored.accession} but its conditions describe "
            f"{claim.accession}")


def test_a_length_claim_matches_the_length_stored(claims):
    """``sequence_length_aa`` must be the length of the span it names.

    Offline, and exact: this catches a stored number that never agreed with
    its own conditions, without asking UniProt anything.
    """
    checked = 0
    for stored, claim in claims.chains:
        if stored.parameter != "sequence_length_aa" or claim.whole:
            continue
        checked += 1
        assert stored.pv.value == float(claim.length), (
            f"{stored.entity.name} stores {stored.pv.value} aa but its "
            f"conditions name residues {claim.start}-{claim.end}, which is "
            f"{claim.length}")
    assert checked >= 20, f"only {checked} span-claiming lengths to check"


def test_every_uniprot_citation_sits_on_a_parameter_this_adapter_writes(claims):
    bad = {(s.entity.name, s.parameter) for s, _ in claims.chains
           if s.parameter not in UNIPROT_PARAMETERS}
    bad |= {(s.entity.name, s.parameter) for s in claims.diffusions
            if s.parameter not in UNIPROT_PARAMETERS}
    bad |= {(s.entity.name, s.parameter) for s, _ in claims.translations
            if s.parameter not in UNIPROT_PARAMETERS}
    assert not bad, f"UniProt cited outside this adapter's remit: {sorted(bad)}"


def test_most_cited_accessions_carry_the_gene_they_were_resolved_from(claims):
    """How many accessions can be checked for IDENTITY, not just for drift.

    An accession is only as good as the thing that confirms it names the
    right protein, and the gene symbol it was resolved from is that thing.
    **82 of the 123 cited accessions carry one** (measured 2026-12-01).

    The other 41 -- AR, MYC, PD-1, PSMA and the immunoglobulins among them
    -- have no ``gene_symbol`` persisted on the entity, so for those the
    only anchor is the stored chain description, which is weaker in a
    specific way: it was copied FROM that record, so it catches the record
    being re-annotated but not an accession that was wrong from the start.
    That limit is stated here rather than hidden behind a coverage number,
    and closing it means re-running the sourcing pass, not editing a test.
    """
    assert len(claims.identities) >= 70, (
        f"only {len(claims.identities)} of "
        f"{len(claims.accessions)} cited accessions have the gene symbol "
        f"they were resolved from, so the identity check below would cover "
        f"little of the library (82 of 123 on 2026-12-01)")


def test_every_derived_diffusion_is_its_own_mass_through_stokes_einstein(
        claims):
    """The derived values, verified by arithmetic rather than a round trip.

    A derivation does not need its own fetch; it needs its input checked.
    The mass each of these rests on is verified live by
    ``test_every_stored_mass_recomputes_from_the_live_sequence``, so
    composing that with this exact recomputation verifies the derived value
    end to end -- without asking UniProt for the same record twice.
    """
    assert claims.diffusions, "no derived diffusion values found"
    for stored in claims.diffusions:
        recorded = parse_derived_mass_kda(stored.pv.conditions)
        mass = get_parameter(stored.entity, "molecular_weight_kda")
        assert mass is not None, (
            f"{stored.entity.name} has a diffusion coefficient derived from "
            f"a mass it no longer stores")
        assert mass.citation == stored.pv.citation, (
            f"{stored.entity.name}: diffusion cites {stored.pv.citation} but "
            f"its mass cites {mass.citation}")
        # The conditions round the mass to two places, which is all the
        # agreement that can be asked of them.
        assert recorded == pytest.approx(mass.value, abs=0.005), (
            f"{stored.entity.name}: conditions say the mass was {recorded} "
            f"kDa, the library stores {mass.value}")
        expected = diffusion_in_water_m2_s(mass.value) * 1e12
        assert stored.pv.value == pytest.approx(expected, rel=1e-9), (
            f"{stored.entity.name}: stores {stored.pv.value} um^2/s, but "
            f"{mass.value} kDa through Stokes-Einstein is {expected}")
        assert stored.pv.provenance is Provenance.DERIVED


# ── live: does UniProt still say it? ────────────────────────────────────
#
# Run with  pytest -m network --run-network
#
# One module-scoped fetch serves every test below, so the whole file costs
# one request per distinct accession rather than one per test. Only the
# tests that ask for `live_records` pay for it, which is what keeps it out
# of the default run.


def _fetch_all_or_skip(accessions) -> Dict[str, dict]:
    """Fetch every record once; skip only on a fault that is not about us.

    The distinction this draws is the point of the function. A connection
    failure, a timeout or a 5xx is UniProt having a bad day and says nothing
    about whether a stored value still matches its record, so it becomes a
    skip that names the host. Everything else -- a 404 for a record we cite,
    a response that will not parse -- is a finding, and findings fail.
    """
    import requests
    from cognisom.library.uniprot_sourcing import _session, fetch_record

    session = _session()
    records: Dict[str, dict] = {}
    for accession in accessions:
        try:
            records[accession] = fetch_record(accession, session)
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout) as exc:
            pytest.skip(
                f"{HOST} unreachable after {len(records)} of "
                f"{len(accessions)} records: {type(exc).__name__}. The "
                f"stored values are unverified by this run, not "
                f"contradicted by it.")
        except requests.exceptions.HTTPError as exc:
            status = getattr(exc.response, "status_code", 0)
            if status >= 500:
                pytest.skip(
                    f"{HOST} returned {status} for {accession}: a server "
                    f"fault is not a disagreement. Unverified, not "
                    f"contradicted.")
            # A 404 means the record this library cites is gone. That is
            # the finding, not a reason to stay quiet.
            raise AssertionError(
                f"UniProt returned {status} for {accession}, which the "
                f"library cites as evidence. A cited record that no longer "
                f"resolves is a dead citation, not an outage.") from exc
        time.sleep(PAUSE)
    return records


@pytest.fixture(scope="module")
def live_records(claims) -> Dict[str, dict]:
    return _fetch_all_or_skip(claims.accessions)


@pytest.mark.network
def test_every_cited_record_still_carries_a_sequence(claims, live_records):
    assert live_records, "nothing fetched"
    for accession, record in live_records.items():
        sequence = record.get("sequence", {}).get("value", "")
        assert sequence, f"{accession} came back with no sequence"
        assert record.get("primaryAccession") == accession, (
            f"asked UniProt for {accession} and it answered with "
            f"{record.get('primaryAccession')}; the accession has been "
            f"merged or replaced")


@pytest.mark.network
def test_every_accession_still_names_the_gene_it_was_resolved_from(
        claims, live_records):
    """The check against the failure that matters most.

    A wrong accession attaches a real citation to the wrong molecule, and
    that survives review in a way an obvious placeholder never does. The
    accession was resolved from a gene symbol, so the record must still
    carry that symbol -- as its primary name or as a synonym, because HGNC
    does rename genes and UniProt keeps the old name when it does.
    """
    checked = 0
    for accession, expected in claims.identities:
        record = live_records.get(accession)
        if record is None:
            continue
        names = set()
        for gene in record.get("genes") or []:
            name = (gene.get("geneName") or {}).get("value")
            if name:
                names.add(name.upper())
            for synonym in gene.get("synonyms") or []:
                if synonym.get("value"):
                    names.add(synonym["value"].upper())
        checked += 1
        assert expected.upper() in names, (
            f"the library resolved {accession} from gene {expected} but the "
            f"record now names {sorted(names)}. Either HGNC renamed the gene "
            f"and dropped the old symbol, or this accession does not name "
            f"the protein the library thinks it does -- which would mean a "
            f"real citation on the wrong molecule.")
    assert checked >= 70, (
        f"only {checked} accessions had a stored gene symbol to check "
        f"against (82 of 123 on 2026-12-01)")


@pytest.mark.network
def test_every_stored_chain_description_still_matches_the_record(
        claims, live_records):
    """The anchor that covers all 123, including the 41 with no symbol.

    Weaker than the gene check and differently useful: the description was
    copied from this record, so agreement does not prove the accession was
    ever right. What it does catch is the record moving underneath a value
    -- a chain re-annotated, renamed or replaced -- which is exactly the
    drift that would make a stored number quietly stale while every
    arithmetic check still passed.
    """
    checked = 0
    for accession, record in live_records.items():
        stored_descriptions = {
            claim.description for s, claim in claims.chains
            if claim.accession == accession}
        if not stored_descriptions:
            continue
        try:
            _start, _end, live_description, _chain = mature_chain(record)
        except SourcingRefused:
            continue        # reported by the chain test, not twice here
        checked += 1
        assert stored_descriptions == {live_description}, (
            f"{accession}: the library's values describe "
            f"{sorted(stored_descriptions)}, the record's chain is now "
            f"{live_description!r}")
    assert checked >= 100, f"only {checked} descriptions checked"


@pytest.mark.network
def test_the_chain_each_value_names_is_still_the_chain_the_code_picks(
        claims, live_records):
    """The span stored must still be the span the module would choose.

    This separates two failures that would otherwise look alike. Here: the
    record's chain annotation has changed, so the number the library would
    write today is not the number it holds. Below: the number does not match
    the span it claims. The first is UniProt moving, the second is a value
    that was never right.
    """
    seen = set()
    for stored, claim in claims.chains:
        if claim.accession in seen:
            continue
        seen.add(claim.accession)
        record = live_records[claim.accession]
        try:
            start, end, description, _chain = mature_chain(record)
        except SourcingRefused as exc:
            pytest.fail(
                f"{stored.entity.name} stores a value from {claim.accession} "
                f"but that record would now be refused: {exc}")
        if claim.whole:
            length = record.get("sequence", {}).get("length", 0)
            assert (start, end) == (1, length), (
                f"{claim.accession} was taken as its whole {length}-residue "
                f"translation but the record now declares a chain at "
                f"{start}-{end} ({description})")
        else:
            assert (start, end) == (claim.start, claim.end), (
                f"{claim.accession}: the library's value is residues "
                f"{claim.start}-{claim.end} ({claim.description}), but the "
                f"record's chain features now give {start}-{end} "
                f"({description})")
    assert len(seen) >= 100, f"only {len(seen)} accessions checked"


@pytest.mark.network
def test_every_stored_length_recomputes_from_the_live_sequence(
        claims, live_records):
    checked = 0
    for stored, claim in claims.chains:
        if stored.parameter != "sequence_length_aa":
            continue
        record = live_records[claim.accession]
        sequence = record.get("sequence", {}).get("value", "")
        expected = len(sequence) if claim.whole else claim.length
        if not claim.whole:
            assert len(sequence) == claim.canonical, (
                f"{claim.accession}: the value was taken from a "
                f"{claim.canonical}-residue sequence, UniProt now returns "
                f"{len(sequence)}")
        checked += 1
        assert stored.pv.value == float(expected), (
            f"{stored.entity.name} stores {stored.pv.value} aa; "
            f"{claim.accession} now gives {expected}")
    assert checked >= 100, f"only {checked} lengths checked"


@pytest.mark.network
def test_every_stored_mass_recomputes_from_the_live_sequence(
        claims, live_records):
    """The mass is a pure function of the span, so it recomputes exactly.

    No tolerance for judgement is needed or given: the residue-mass table is
    fixed, so a disagreement beyond float noise means the sequence changed
    or the stored number was never the mass of that span.
    """
    masses = {"molecular_weight_kda", "constant_region_mass_kda"}
    checked = 0
    for stored, claim in claims.chains:
        if stored.parameter not in masses:
            continue
        record = live_records[claim.accession]
        sequence = record.get("sequence", {}).get("value", "")
        span = sequence if claim.whole else sequence[claim.start - 1:claim.end]
        expected = sequence_mass_da(span) / 1000.0
        checked += 1
        where = ("its whole translation" if claim.whole
                 else f"residues {claim.start}-{claim.end}")
        assert stored.pv.value == pytest.approx(expected, rel=1e-9), (
            f"{stored.entity.name} stores {stored.pv.value} kDa for "
            f"{claim.accession} {where}, which now weighs "
            f"{expected:.6f} kDa")
    assert checked >= 100, f"only {checked} masses checked"


@pytest.mark.network
def test_the_hand_curated_value_is_still_the_full_translation(
        claims, live_records):
    """Fas ligand: refused by the module, chosen by a human, still checked.

    The sourcing module declined this record -- four declared chains, and
    which one the entity represents is a modelling decision. A human made
    that decision and wrote down what they chose, which is what keeps the
    value re-verifiable in spite of the judgement in it. A curated value is
    not an unverifiable one.
    """
    assert claims.translations, (
        "the hand-curated full-translation value is gone; if it was "
        "removed deliberately, remove this test with it")
    for stored, declared_aa in claims.translations:
        record = live_records[stored.accession]
        sequence = record.get("sequence", {}).get("value", "")
        assert len(sequence) == declared_aa, (
            f"{stored.entity.name} records the full translation of "
            f"{stored.accession} as {declared_aa} aa; UniProt now returns "
            f"{len(sequence)}")
        if stored.parameter in {"molecular_weight_kda",
                                "constant_region_mass_kda"}:
            expected = sequence_mass_da(sequence) / 1000.0
            # Three decimal places, because this value was typed by a human
            # and not written by the pass: Fas ligand is stored as 31.485
            # against a computed 31.48471618. The tolerance is the rounding
            # half-interval of the precision it was recorded at -- 0.5 Da --
            # and not a number chosen to make the test pass. It stays far
            # below the thing the check is for: one residue is about 110 Da,
            # so any real change to the sequence is 200x this bound.
            assert stored.pv.value == pytest.approx(expected, abs=0.0005), (
                f"{stored.entity.name} stores {stored.pv.value} kDa; the "
                f"full translation of {stored.accession} weighs {expected}")
        elif stored.parameter == "sequence_length_aa":
            assert stored.pv.value == float(declared_aa)


@pytest.mark.network
def test_the_mass_and_the_length_are_still_one_molecule(claims, live_records):
    """Both come from one span, so the implied residue mass is bounded.

    A last sanity check that does not depend on the parser: whatever the
    spans say, a protein averages about 110 Da per residue.
    """
    for stored, claim in claims.chains:
        if stored.parameter != "sequence_length_aa":
            continue
        mass = (get_parameter(stored.entity, "molecular_weight_kda")
                or get_parameter(stored.entity, "constant_region_mass_kda"))
        if mass is None or mass.provenance is Provenance.PLACEHOLDER:
            continue
        implied = mass.value * 1000.0 / stored.pv.value
        assert 90 < implied < 135, (
            f"{stored.entity.name}: {mass.value} kDa over "
            f"{stored.pv.value} aa implies {implied:.0f} Da per residue")
        assert not math.isnan(implied)
