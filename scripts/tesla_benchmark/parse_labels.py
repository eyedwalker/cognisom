exec(open(__file__.rsplit("/",1)[0] + "/_boot.py").read())
import sys, collections, xlsx_read

def load(path="downloads/mmc4.xlsx"):
    it = xlsx_read.rows(path, "master-bindings-selected")
    hdr = next(it)
    col = {h: i for i, h in enumerate(hdr)}
    out = []
    for r in it:
        g = lambda k: (r[col[k]] if col[k] < len(r) else "")
        def num(k):
            v = g(k).strip()
            try:
                return float(v)
            except ValueError:
                return None
        out.append({
            "pmhc": g("PMHC"), "patient": g("PATIENT_ID").strip(),
            "tissue": g("TISSUE_TYPE").strip(),
            "allele": g("MHC").strip(), "peptide": g("ALT_EPI_SEQ").strip(),
            "length": num("PEP_LEN"),
            "measured_nm": num("MEASURED_BINDING_AFFINITY"),
            "netmhcpan_nm": num("NETMHC_PAN_BINDING_AFFINITY"),
            "abundance": num("TUMOR_ABUNDANCE"),
            "stability": num("BINDING_STABILITY"),
            "agretopicity": num("AGRETOPICITY"),
            "foreignness": num("FOREIGNNESS"),
            "validated": int(float(g("VALIDATED"))) if g("VALIDATED").strip() else 0,
        })
    return out

if __name__ == "__main__":
    rows = load(sys.argv[1] if len(sys.argv) > 1 else "downloads/mmc4.xlsx")
    print(f"rows {len(rows)}  positives {sum(r['validated'] for r in rows)}")
    print(f"distinct (allele,peptide) {len({(r['allele'], r['peptide']) for r in rows})}")
    per = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        per[r["patient"]][0] += 1
        per[r["patient"]][1] += r["validated"]
    print("\npatient   n   pos   rate")
    for p in sorted(per, key=lambda x: int(x)):
        n, pos = per[p]
        print(f"  {p:>4}  {n:4d}  {pos:4d}  {100*pos/n:5.1f}%")
    print("\ncompleteness:")
    for k in ("measured_nm", "netmhcpan_nm", "abundance", "stability",
              "agretopicity", "foreignness"):
        print(f"  {k:16s} {sum(1 for r in rows if r[k] is not None):4d}/{len(rows)}")
    # the recorded cross-check: measured binding under 50 nM
    sub = [r for r in rows if r["measured_nm"] is not None and r["measured_nm"] < 50]
    hits = sum(r["validated"] for r in sub)
    print(f"\nmeasured <50nM: {hits}/{len(sub)} = {100*hits/len(sub):.1f}% "
          f"precision; misses {sum(r['validated'] for r in rows) - hits} of "
          f"{sum(r['validated'] for r in rows)}")
    print("alleles:", len({r["allele"] for r in rows}))
