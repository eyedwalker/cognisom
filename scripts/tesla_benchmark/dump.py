exec(open(__file__.rsplit("/",1)[0] + "/_boot.py").read())
import sys, parse_labels as labels
rows = labels.load(sys.argv[1])
keys = ["pmhc","patient","tissue","allele","peptide","length","measured_nm",
        "netmhcpan_nm","abundance","stability","agretopicity","foreignness",
        "validated"]
with open(sys.argv[2], "w") as fh:
    fh.write("\t".join(keys) + "\n")
    for r in rows:
        fh.write("\t".join("" if r[k] is None else str(r[k]) for k in keys) + "\n")
print("wrote", sys.argv[2], len(rows), "rows")
