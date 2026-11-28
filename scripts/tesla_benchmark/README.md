# Re-deriving the TESLA ranking benchmark

Scores the ranking the platform ships against the TESLA consortium's
published T-cell validation labels, and places the result among the 25
teams. Every number in `cognisom/validation/tesla_ranking_benchmark.py`
comes from these scripts.

## Why there is no data file here

Wells 2020 (PMID 33038342) is **not open access**, so its supplement is
not ours to redistribute in an Apache-2.0 repository. `fetch.sh` pulls
the two tables from the publisher's CDN at run time; nothing downloaded
is committed. The validation module stores only aggregate statistics,
which is citation, not redistribution.

## Running it

    ./fetch.sh                      # -> downloads/mmc4.xlsx, mmc5.xlsx
    ./run.sh

`run.sh` needs an interpreter with the real MHCflurry. On this machine
that is `$HOME/.venvs/mhcflurry/bin/python` (3.11): `./venv` is 3.13 and
silently falls back to the PWM scorer, which would make the whole
exercise meaningless. `score.py` refuses to run on the fallback and
refuses again if any single pair falls back mid-run.

## Two traps these scripts exist to not re-step in

**Parse cells by their `r` reference, never positionally.** An absent
blank cell shifts every later column, and the shift is silent.

**An affinity in nM must be negated before it is used as a score.**
Lower nM is a better binder. Ranked descending by mistake it becomes the
anti-ranking and scores *below* the base rate -- which is how the first
run of this benchmark reported netMHCpan at 0.045 instead of 0.201.

Downloads land in their own directory and the scripts run from this one,
with paths passed as arguments, because the supplement is third-party
data: `python -I` keeps the download directory off `sys.path`.
