"""Write the text-rate Colab notebooks: notebooks/textrate_colab.ipynb (all runs, one session) and
textrate_colab_A/B/C.ipynb (the same cells, each limited to one share of RUNS so three Colab sessions train at
once). Edit this script, not the notebooks, then rerun: python scripts/textrate_notebooks.py
"""
import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"
# Which runs each parallel notebook trains. Disjoint on purpose: two sessions must never train the same run,
# since the skip check only sees a finished json and both would write the same checkpoint.
SHARDS = {
    "A": "untrained baselines, rate 0 and rate 5",
    "B": "rate 20, seeds 1 and 2 (seed 0 trains on the Mac, ADR-TR18)",
    "C": "rate 50",
}


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def cells_for(shard):
    title = "# Text-rate experiment on Colab" + (f", part {shard} of 3" if shard else "")
    if shard:
        scope = (f"**This notebook trains only part {shard}: {SHARDS[shard]}.** Parts A, B and C split the runs "
                 "with no overlap: open each in its own Colab session (own GPU) and run all three at once. Do not "
                 "also run `textrate_colab.ipynb` while they run, and do not open the same part twice.")
    else:
        scope = ("This notebook trains every run in one session. To train in three sessions at once, use "
                 "`textrate_colab_A.ipynb`, `_B` and `_C` instead (never together with this one).")
    shard_line = f'SHARD = "{shard}"' if shard else "SHARD = None"
    return [
md(title + "\n\n" + scope + """

Driver for the `.ledgers/text-rate/` ledger (ADR-TR12). Set **Runtime → Change runtime type → A100 or L4 GPU**,
then **Runtime → Run all**. The notebook only runs the repo's scripts with arguments; it never edits code.

- Checkpoints: `MyDrive/textrate/ckpt/`. Results: `MyDrive/textrate/results/runs/`.
- If the session dies, run all cells again: finished runs (json on Drive) are skipped and the current run
  resumes from its last epoch checkpoint.
- To push the result files to `feature/text-rate`, add Colab secrets `GH_TOKEN`, `GIT_NAME`, `GIT_EMAIL`
  and set `PUSH = True` below. Otherwise copy `MyDrive/textrate/results/runs/` into the repo by hand.
"""),
code("""
# Settings. T06 and T07 add their runs to RUNS here; no other cell needs editing.
import os, subprocess, sys
from pathlib import Path

os.environ["RESULTS_USER"] = "ahmetsukrukilic"   # before any script runs
REPO_URL = "https://github.com/AhmetSukruKilic/nlp-final-project.git"
BRANCH = "feature/text-rate"
REPO = Path("/content/nlp-final-project")
DATA = Path("/content/textrate_data")
DRIVE = Path("/content/drive/MyDrive/textrate")
CKPT = DRIVE / "ckpt"
OUT = DRIVE / "results" / "runs"
PUSH = False
""" + shard_line + """

# Untrained baselines first (ADR-TR10), then the 12 supervised runs (ADR-TR04).
# Each entry: arch, train ("untrained" means --epochs 0), rate (percent), seed; optional "extra" CLI args.
RUNS = [dict(arch="resnet18", train="untrained", seed=s) for s in (0, 1, 2)]
RUNS += [dict(arch="resnet18", train="sup", rate=r, seed=s) for r in (0, 5, 20, 50) for s in (0, 1, 2)]

# Parallel parts (textrate_colab_A/B/C.ipynb): each keeps a disjoint share of RUNS. Runs added later
# (T06, T07) belong to no part: train them with SHARD = None.
PARTS = {"A": lambda r: r["train"] == "untrained" or (r["train"] == "sup" and r.get("rate") in (0, 5)),
         "B": lambda r: r["train"] == "sup" and r.get("rate") == 20,
         "C": lambda r: r["train"] == "sup" and r.get("rate") == 50}
if SHARD is not None:
    RUNS = [r for r in RUNS if r["arch"] == "resnet18" and PARTS[SHARD](r)]


def run_id(r):
    if r["train"] == "untrained":
        return f'{r["arch"]}-untrained-s{r["seed"]}'
    return f'{r["arch"]}-{r["train"]}-r{r["rate"]:02d}-s{r["seed"]}'


# Runs trained on another machine: never trained here, whatever SHARD is (ADR-TR18: r20-s0 on the Mac).
ELSEWHERE = {"resnet18-sup-r20-s0"}
RUNS = [r for r in RUNS if run_id(r) not in ELSEWHERE]


def sh(cmd, cwd=None):
    \"\"\"Run a command, stream its output, stop the notebook if it fails.\"\"\"
    print("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, shell=isinstance(cmd, str), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"exit code {p.returncode}")


print(f"part {SHARD}:" if SHARD else "all parts:", len(RUNS), "runs:", ", ".join(run_id(r) for r in RUNS))
"""),
code("""
# 1. GPU and Google Drive
!nvidia-smi
from google.colab import drive
drive.mount("/content/drive")
CKPT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
"""),
code("""
# 2. Clone or update the repo on feature/text-rate; install requirements except torch (Colab has it)
if (REPO / ".git").exists():
    sh(["git", "fetch", "origin", BRANCH], cwd=REPO)
    sh(["git", "checkout", BRANCH], cwd=REPO)
    sh(["git", "pull", "--ff-only", "origin", BRANCH], cwd=REPO)
else:
    sh(["git", "clone", "--branch", BRANCH, REPO_URL, str(REPO)])
sh("grep -v '^torch' requirements.txt > /tmp/requirements-notorch.txt", cwd=REPO)
sh([sys.executable, "-m", "pip", "install", "-q", "-r", "/tmp/requirements-notorch.txt"], cwd=REPO)
sh(["git", "log", "--oneline", "-1"], cwd=REPO)
"""),
code("""
# 3. Fonts (gitignored, so fetched on every fresh machine)
sh(["bash", "scripts/fetch_fonts.sh"], cwd=REPO)
"""),
code("""
# 4. Data: the 10 classes' train photos and 50 val photos per class (about 20-30 min, only once per session)
if (DATA / "train.npz").exists() and (DATA / "val.npz").exists():
    print("data present in", DATA)
else:
    sh([sys.executable, "-m", "scripts.textrate_fetch", "--out", str(DATA)], cwd=REPO)
"""),
code("""
# 5. Runs, in RUNS order. A run whose json is on Drive is skipped; an unfinished one resumes from its checkpoint.
for r in RUNS:
    rid = run_id(r)
    if (OUT / f"{rid}.json").exists():
        print(f"{rid}: done, skipped")
        continue
    cmd = [sys.executable, "-m", "scripts.textrate_train", "--data", str(DATA), "--arch", r["arch"],
           "--seed", str(r["seed"]), "--ckpt-dir", str(CKPT), "--out", str(OUT)]
    if r["train"] == "untrained":
        cmd += ["--epochs", "0"]
    else:
        cmd += ["--train", r["train"], "--rate", str(r["rate"])]
    cmd += [str(a) for a in r.get("extra", [])]
    sh(cmd, cwd=REPO)
print("all runs finished:", sorted(p.stem for p in OUT.glob("*.json")))
"""),
code("""
# 6. Copy the Drive results into the clone
import shutil
dest = REPO / "results" / os.environ["RESULTS_USER"] / "textrate" / "runs"
dest.mkdir(parents=True, exist_ok=True)
for f in sorted(OUT.glob("*.csv")) + sorted(OUT.glob("*.json")):
    shutil.copy2(f, dest / f.name)
print(len(list(dest.iterdir())), "files in", dest)
"""),
code("""
# 7. Optional: commit the result files to feature/text-rate (PUSH = True in the settings cell)
if PUSH:
    from datetime import date
    from google.colab import userdata
    token = userdata.get("GH_TOKEN")
    ident = ["-c", f"user.name={userdata.get('GIT_NAME')}", "-c", f"user.email={userdata.get('GIT_EMAIL')}"]
    git = lambda *a: sh(["git", *ident, *a], cwd=REPO)
    git("add", "--", "results/ahmetsukrukilic/textrate/runs/*")
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO).returncode == 0:
        print("nothing new to commit")
    else:
        git("commit", "-m", f"T05: text-rate runs {date.today().isoformat()}")
        url = REPO_URL.replace("https://", f"https://x-access-token:{token}@")
        for args in (["pull", "--rebase", url, BRANCH], ["push", url, f"HEAD:{BRANCH}"]):
            p = subprocess.run(["git", *ident, *args], cwd=REPO, capture_output=True, text=True)
            print((p.stdout + p.stderr).replace(token, "***"))
            if p.returncode != 0:
                raise RuntimeError(f"git {args[0]} failed")
        print("pushed to", BRANCH)
else:
    print("PUSH is False: copy MyDrive/textrate/results/runs/ into the repo by hand, or set PUSH = True")
"""),
    ]


def write(shard):
    nb = {"cells": cells_for(shard), "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
          "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    path = NB_DIR / (f"textrate_colab_{shard}.ipynb" if shard else "textrate_colab.ipynb")
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("wrote", path.relative_to(NB_DIR.parent))


if __name__ == "__main__":
    for shard in (None, *SHARDS):
        write(shard)
