exec(open(__file__.rsplit("/",1)[0] + "/_boot.py").read())
import collections, statistics, sys, xlsx_read

it = xlsx_read.rows(sys.argv[1], "auprc-by-team-patient-all")
hdr = next(it)
col = {h: i for i, h in enumerate(hdr)}
per_team = collections.defaultdict(dict)
rows = 0
for r in it:
    team = r[col["TEAM"]].strip()
    pid = r[col["PATIENT_ID"]].strip()
    try:
        auprc = float(r[col["AUPRC"]])
    except (ValueError, IndexError):
        continue
    per_team[team][pid] = auprc
    rows += 1

allv = [v for d in per_team.values() for v in d.values()]
print(f"rows {rows}  teams {len(per_team)}  "
      f"pooled median {statistics.median(allv):.3f}")
print(f"patients present: {sorted({p for d in per_team.values() for p in d}, key=int)}")

OURS = float(sys.argv[2])
meds = sorted(((statistics.median(d.values()), t, len(d))
               for t, d in per_team.items()), reverse=True)
print(f"\nteam medians (ours = {OURS:.3f} on 6 patients)")
placed = False
for m, t, n in meds:
    if not placed and OURS > m:
        print(f"  >>> COGNISOM  {OURS:.3f}  (6 patients) <<<")
        placed = True
    print(f"      {t:<14} {m:.3f}  ({n} patients)")
if not placed:
    print(f"  >>> COGNISOM  {OURS:.3f}  (6 patients) -- last <<<")
better = sum(1 for m, _, _ in meds if m > OURS)
print(f"\nteams with a HIGHER median: {better} of {len(meds)}")

# Only the teams scored on all 6, the like-for-like set.
six = [(statistics.median(d.values()), t) for t, d in per_team.items()
       if len(d) == 6]
six.sort(reverse=True)
print(f"\nteams scored on all 6 patients: {len(six)}")
print(f"  their median-of-medians {statistics.median([m for m, _ in six]):.3f}")
print(f"  teams of those above us: {sum(1 for m, _ in six if m > OURS)}")
