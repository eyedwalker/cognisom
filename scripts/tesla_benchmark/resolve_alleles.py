"""Resolve TESLA's 2-field HLA alleles to foldable class I heavy chains.

WHY THIS FILE EXISTS, AND WHY IT IS NOT A THREE-LINE API CALL
-------------------------------------------------------------
The ESM Atlas has a UniProt resolver that looks like exactly the right
tool. Asked for ``P01892`` -- HLA-A*02:01 -- it returns **P04439**, which
is HLA-A at *gene* level, with the generic sequence and the generic
content hash, HTTP 200, no warning. The response's own ``accession``
field is the only place the substitution is visible.

The class I peptide-binding groove is precisely what differs between
alleles. A pipeline that resolved alleles that way would fold the same
groove 608 times and report a confident null, and nothing downstream
could detect it: every structure would look fine, every pLDDT would be
high, and the answer would be wrong. So the alleles come from
IPD-IMGT/HLA instead, and three things are checked rather than assumed:

1. The IMGT **P-group** of the chosen reference allele must start with
   the 2-field name asked for. A P-group is *defined* as identical in the
   antigen-recognition domain, so this is the check that the resolution
   preserved the thing being folded.
2. The signal peptide is removed using IMGT's **own per-allele feature
   annotation**, never a hardcoded offset.
3. The resolved construct chains must be mutually **distinct**. If a
   collapse like the one above ever happens again, that assertion fails
   before any token is spent.

THE CONSTRUCT
-------------
Extracellular domain only. The full mature chain carries a
transmembrane helix and a cytoplasmic tail, and folding a membrane
protein with no membrane is predictably wrong in a region nobody asked
about -- while costing tokens in all 608 submissions. The boundary is
sourced per locus from UniProt rather than guessed; see
:data:`EXTRACELLULAR`.

Run it:

    python scripts/tesla_benchmark/resolve_alleles.py --verify
    python scripts/tesla_benchmark/resolve_alleles.py --write-manifest

``--verify`` re-fetches and checks every sequence against the committed
manifest's SHA-256, so a silent IMGT revision is caught rather than
quietly changing a pre-registered analysis. The sequences themselves are
gitignored; the manifest pins them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "alleles_manifest.tsv")
SEQUENCES = os.path.join(HERE, "alleles.json")

IPD_INDEX = "https://www.ebi.ac.uk/cgi-bin/ipd/api/allele?project=HLA&limit=1000"
IPD_ALLELE = "https://www.ebi.ac.uk/cgi-bin/ipd/api/allele/"

#: The 13 distinct 2-field alleles in TESLA Table S4, in sorted order.
TESLA_ALLELES = (
    "A*01:01", "A*02:01", "A*03:01", "A*11:01", "A*24:02", "A*68:01",
    "B*07:02", "B*08:01", "B*27:05", "B*44:02", "B*57:01",
    "C*05:01", "C*06:02",
)

#: Length of the extracellular topological domain, in MATURE numbering
#: (i.e. after the signal peptide), per locus -- with the UniProt entry
#: it came from. Fetched 2026-12-10.
#:
#: A  P04439  signal 1-24, Extracellular 25-308  -> mature 1-284
#: B  P01889  signal 1-24, Extracellular 25-309  -> mature 1-285
#: C  P10321  signal 1-24, Extracellular 25-308  -> mature 1-284
#:
#: All three loci agree with IMGT that the signal peptide is 24 residues,
#: which is two independent sources for the one offset everything else
#: depends on.
EXTRACELLULAR = {
    "A": ("P04439", 284),
    "B": ("P01889", 285),
    "C": ("P10321", 284),
}

#: Mature beta-2-microglobulin: UniProt P61769 residues 21-119, the
#: chain annotated "Beta-2-microglobulin". The 119-residue precursor
#: includes a 20-residue signal peptide that is not in the assembled
#: molecule.
B2M_ACCESSION = "P61769"
B2M_MATURE = (
    "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWS"
    "FYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM"
)

MANIFEST_COLUMNS = (
    "tesla_allele", "reference_allele", "imgt_accession", "imgt_release",
    "p_group", "signal_len", "precursor_len", "mature_len",
    "construct_len", "uniprot_boundary", "construct_sha256",
)


def _get_json(url):
    """One GET, with a certificate bundle that actually resolves.

    ``requests`` carries certifi; the stdlib opener under ``python -I``
    on this machine has no local issuer certificate and fails the
    handshake, which is a confusing way to learn about an SSL store.
    """
    import requests
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def _sha256(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def resolve(alleles=TESLA_ALLELES, verbose=True):
    """Fetch each allele's foldable heavy chain. Returns a dict by 2-field name."""
    index = {r["name"]: r["accession"] for r in _get_json(IPD_INDEX)["data"]}
    out = {}
    for two in alleles:
        candidates = sorted(n for n in index if n.startswith(two + ":"))
        if not candidates:
            raise SystemExit(f"{two}: no 4-field allele in the IMGT index page")
        name = candidates[0]
        accession = index[name]
        record = _get_json(IPD_ALLELE + accession)

        protein = record["sequence"]["protein"]
        features = {f["type"]: f for f in record["feature"]["protein"]}
        if "signal" not in features:
            raise SystemExit(f"{two}: IMGT gives no signal-peptide feature; "
                             "refusing to guess the offset")
        signal_len = features["signal"]["length"]
        mature = protein[signal_len:]

        locus = two[0]
        uniprot, construct_len = EXTRACELLULAR[locus]
        if len(mature) < construct_len:
            raise SystemExit(
                f"{two}: mature chain is {len(mature)} residues, shorter than "
                f"the {construct_len}-residue extracellular domain {uniprot} "
                "describes")
        construct = mature[:construct_len]

        p_group = (record.get("wmda", {}).get("P_group") or {}).get("name") or ""
        if not p_group.startswith(two):
            raise SystemExit(
                f"{two}: resolved to {name}, whose P-group is {p_group!r}. A "
                "P-group is identical in the antigen-recognition domain, so "
                "this resolution did not preserve the binding groove.")

        out[two] = {
            "tesla_allele": two,
            "reference_allele": name,
            "imgt_accession": accession,
            "imgt_release": record.get("release_version"),
            "p_group": p_group,
            "signal_len": signal_len,
            "precursor_len": len(protein),
            "mature_len": len(mature),
            "construct_len": len(construct),
            "uniprot_boundary": uniprot,
            "construct_sha256": _sha256(construct),
            "construct": construct,
        }
        if verbose:
            print(f"  {two:9s} -> {name:17s} {accession}  P-group {p_group}")

    distinct = {r["construct"] for r in out.values()}
    if len(distinct) != len(out):
        raise SystemExit(
            f"REFUSING: {len(out)} alleles resolved to only {len(distinct)} "
            "distinct chains. This is the allele-to-gene collapse this file "
            "exists to prevent.")
    return out


def read_manifest(path=MANIFEST):
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        assert tuple(header) == MANIFEST_COLUMNS, header
        rows = {}
        for line in fh:
            if not line.strip():
                continue
            values = line.rstrip("\n").split("\t")
            row = dict(zip(header, values))
            for key in ("signal_len", "precursor_len", "mature_len",
                        "construct_len"):
                row[key] = int(row[key])
            rows[row["tesla_allele"]] = row
        return rows


def write_manifest(resolved, path=MANIFEST):
    with open(path, "w") as fh:
        fh.write("\t".join(MANIFEST_COLUMNS) + "\n")
        for two in sorted(resolved):
            row = resolved[two]
            fh.write("\t".join(str(row[c]) for c in MANIFEST_COLUMNS) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="re-fetch and check against the committed manifest")
    parser.add_argument("--write-manifest", action="store_true",
                        help="regenerate the manifest (do this deliberately)")
    args = parser.parse_args(argv)

    print(f"resolving {len(TESLA_ALLELES)} TESLA alleles from IPD-IMGT/HLA")
    resolved = resolve()
    releases = sorted({r["imgt_release"] for r in resolved.values()})
    print(f"\nIMGT/HLA release: {', '.join(releases)}")
    print(f"distinct construct chains: {len({r['construct'] for r in resolved.values()})}"
          f" of {len(resolved)}")

    tokens = sum(r["construct_len"] for r in resolved.values())
    print(f"construct lengths: {min(r['construct_len'] for r in resolved.values())}"
          f"-{max(r['construct_len'] for r in resolved.values())} residues"
          f"  (heavy chains total {tokens})")

    if args.write_manifest:
        write_manifest(resolved)
        print(f"\nwrote {MANIFEST}")

    with open(SEQUENCES, "w") as fh:
        json.dump({k: {c: v[c] for c in list(MANIFEST_COLUMNS) + ["construct"]}
                   for k, v in resolved.items()}, fh, indent=2)
    print(f"wrote {SEQUENCES} (gitignored: IMGT sequence data)")

    if args.verify:
        pinned = read_manifest()
        bad = []
        for two, row in sorted(resolved.items()):
            if two not in pinned:
                bad.append(f"{two}: not in the manifest")
                continue
            for column in MANIFEST_COLUMNS:
                if str(row[column]) != str(pinned[two][column]):
                    bad.append(f"{two}.{column}: fetched {row[column]!r}, "
                               f"manifest {pinned[two][column]!r}")
        for two in sorted(set(pinned) - set(resolved)):
            bad.append(f"{two}: in the manifest, not resolved now")
        if bad:
            print("\nMANIFEST MISMATCH -- IMGT may have revised a sequence.")
            for line in bad:
                print(f"  {line}")
            print("\nA pre-registered analysis pinned these. Do not regenerate "
                  "the manifest to make this pass without saying so.")
            return 1
        print(f"\nverified: all {len(pinned)} alleles match the committed manifest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
