#!/usr/bin/env bash
# Run on your Mac, from the repo root, after the HPC log says "q02 done":
#   bash hpc/fetch_q02.sh
# Copies the Q02 results back from the cluster (you type your DTU password) and runs the ledger's check:
# the en, es, ru, zh numbers must equal the published ones.
# Override if needed: HPC=s245109@login.hpc.dtu.dk REMOTE=nlp-final-project bash hpc/fetch_q02.sh
set -euo pipefail
cd "$(dirname "$0")/.."

HPC="${HPC:-s245109@login.hpc.dtu.dk}"
REMOTE="${REMOTE:-nlp-final-project}"   # repo folder in your HPC home
DEST=results/uffe0520/core
mkdir -p "$DEST"

echo "== copying results from $HPC:$REMOTE/$DEST (DTU VPN must be on)"
scp "$HPC:$REMOTE/$DEST/vlm_*" "$DEST/"

PY=.venv/bin/python
[ -x "$PY" ] || PY=python3
echo "== checking that the published 4-language numbers did not change"
"$PY" - <<'EOF'
import io, subprocess, pandas as pd
from src.config import ROOT
new_dir = ROOT / "results" / "uffe0520" / "core"
for name, keys in (("vlm_layers.csv", ["readout", "pair", "lang", "layer"]),
                   ("vlm_behaviour_summary.csv", ["lang", "route", "ask"])):
    old = pd.read_csv(io.StringIO(subprocess.check_output(
        ["git", "show", f"origin/main:results/ahmetsukrukilic/core/{name}"], text=True)))
    new = pd.read_csv(new_dir / name)
    missing = {"en", "es", "fr", "ru", "ar", "ja", "zh"} - set(new.lang.dropna())
    assert not missing, f"{name}: languages missing: {missing}"
    m = old.merge(new, on=keys, suffixes=("_old", "_new"))
    assert len(m) == len(old), f"{name}: {len(old) - len(m)} old rows missing"
    col = "top1" if name == "vlm_layers.csv" else "correct"
    diff = (m[f"{col}_old"] - m[f"{col}_new"]).abs()
    if diff.max() >= 1e-9:
        print(m.loc[diff >= 1e-9, keys + [f"{col}_old", f"{col}_new"]].to_string(index=False))
        raise SystemExit(f"{name}: {int((diff >= 1e-9).sum())} old numbers changed (see rows above)")
    print(f"{name} ok: {len(old)} old rows identical, {len(new)} rows now")
print("Q02 check passed. Tell Claude: 'Q02 results are in results/uffe0520/core, finish Q02'.")
EOF
