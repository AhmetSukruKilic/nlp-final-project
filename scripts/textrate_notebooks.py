"""Write the text-rate Colab notebook notebooks/textrate_colab.ipynb. One session trains every run not yet
finished, up to PARALLEL at once on its one GPU. Edit this script, not the notebook, then rerun:
python scripts/textrate_notebooks.py
"""
import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def cells():
    return [
md("""
# Text-rate experiment on Colab

One session trains every run that is not finished yet, up to `PARALLEL` at once on the one GPU.
Never open this notebook in two sessions at the same time: both would train the same runs.

Driver for the `.ledgers/text-rate/` ledger (ADR-TR12). Set **Runtime → Change runtime type → H100 or A100 GPU**,
then **Runtime → Run all**. The notebook only runs the repo's scripts with arguments; it never edits code.

- Checkpoints: `MyDrive/textrate/ckpt/`. Results: `MyDrive/textrate/results/runs/`.
- A run is skipped when its json is on Drive or already committed in the repo
  (`results/ahmetsukrukilic/textrate/runs/`). If the session dies, run all cells again: unfinished runs
  resume from their last epoch checkpoint on Drive.
- To push the result files to `feature/text-rate`, add Colab secrets `GH_TOKEN`, `GIT_NAME`, `GIT_EMAIL`
  and set `PUSH = True` below. Otherwise copy `MyDrive/textrate/results/runs/` into the repo by hand.
"""),
code("""
# Settings. New runs go into RUNS here; no other cell needs editing.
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
PARALLEL = 4   # runs at once on the one GPU; the CPUs are split between them. 1 = one after another.

# Untrained baselines first (ADR-TR10), then the 12 supervised runs (ADR-TR04).
# Each entry: arch, train ("untrained" means --epochs 0), rate (percent), seed; optional "extra" CLI args.
RUNS = [dict(arch="resnet18", train="untrained", seed=s) for s in (0, 1, 2)]
RUNS += [dict(arch="resnet18", train="sup", rate=r, seed=s) for r in (0, 5, 20, 50) for s in (0, 1, 2)]


def run_id(r):
    if r["train"] == "untrained":
        return f'{r["arch"]}-untrained-s{r["seed"]}'
    return f'{r["arch"]}-{r["train"]}-r{r["rate"]:02d}-s{r["seed"]}'


def sh(cmd, cwd=None, prefix=""):
    \"\"\"Run a command, stream its output (each line after `prefix`), stop the notebook if it fails.\"\"\"
    print(prefix + "$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, shell=isinstance(cmd, str), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(prefix + line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"exit code {p.returncode}")


print(len(RUNS), "runs in the grid")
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
# 5. Runs not finished yet, PARALLEL at a time, started in RUNS order. Done = json on Drive or committed in the
# repo. An unfinished run resumes from its checkpoint on Drive. Output lines carry the run id. Results do not
# depend on PARALLEL or on the worker count: each photo's crop, flip and paste come from (seed, epoch, index).
from concurrent.futures import ThreadPoolExecutor

COMMITTED = REPO / "results" / os.environ["RESULTS_USER"] / "textrate" / "runs"
done = lambda r: (OUT / f"{run_id(r)}.json").exists() or (COMMITTED / f"{run_id(r)}.json").exists()
todo = [r for r in RUNS if not done(r)]
print(len(RUNS) - len(todo), "done, skipped;", len(todo), "to train:", ", ".join(run_id(r) for r in todo))
for r in todo:
    ck = CKPT / f"{run_id(r)}.pt"
    print(f"  {run_id(r)}: " + ("resumes from checkpoint on Drive" if ck.exists() else "starts from epoch 1"))
# Each run holds all 13000 train photos in RAM (2.6 GB) plus torch and CUDA, about 6 GB in all. Too many at
# once and the kernel kills them all (exit code -9), so the free RAM caps PARALLEL.
import psutil
RAM_PER_RUN_GB = 6
free_gb = psutil.virtual_memory().available / 1e9
at_once = max(1, min(PARALLEL, len(todo), int(free_gb // RAM_PER_RUN_GB)))
WORKERS = max(1, (os.cpu_count() or 1) // at_once)
print(f"{free_gb:.0f} GB RAM free, {os.cpu_count()} CPUs: {at_once} runs at once (PARALLEL = {PARALLEL}), "
      f"{WORKERS} data workers each")
if (os.cpu_count() or 1) <= 4:
    print("warning: few CPUs, so data loading limits speed. Runtime -> Change runtime type -> H100 or A100, High-RAM.")


def train(r):
    cmd = [sys.executable, "-m", "scripts.textrate_train", "--data", str(DATA), "--arch", r["arch"],
           "--seed", str(r["seed"]), "--ckpt-dir", str(CKPT), "--out", str(OUT), "--workers", str(WORKERS)]
    if r["train"] == "untrained":
        cmd += ["--epochs", "0"]
    else:
        cmd += ["--train", r["train"], "--rate", str(r["rate"])]
    cmd += [str(a) for a in r.get("extra", [])]
    try:
        sh(cmd, cwd=REPO, prefix=f"[{run_id(r)}] ")
    except Exception as e:
        return f"{run_id(r)}: {e}"


with ThreadPoolExecutor(max_workers=at_once) as pool:
    failed = [f for f in pool.map(train, todo) if f]
if failed:
    raise RuntimeError("failed runs (run this cell again to retry them): " + "; ".join(failed))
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


def write():
    nb = {"cells": cells(), "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
          "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    path = NB_DIR / "textrate_colab.ipynb"
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("wrote", path.relative_to(NB_DIR.parent))


if __name__ == "__main__":
    write()
