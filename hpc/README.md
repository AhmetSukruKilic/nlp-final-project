# Running Q02 on DTU HPC

Q02 reruns the vision-language model (Qwen2.5-VL-3B) on all seven languages. It needs a GPU with
32 GB or more, so it runs on DTU HPC, not on a laptop. Four steps, about 10 minutes of your time; the
job itself runs for a few hours.

## 1. Log in (on your Mac)

Turn on the DTU VPN (Cisco), then:

```bash
ssh s245109@login.hpc.dtu.dk
```

Type your DTU password and approve the Authenticator prompt.

## 2. Get the code (on the HPC, first time only)

```bash
git clone https://github.com/AhmetSukruKilic/nlp-final-project.git
cd nlp-final-project
```

If GitHub asks for a password, the repo is private: use a GitHub personal access token as the
password, or ask Ahmet to add you as a collaborator first. Later times: `cd nlp-final-project && git pull`.

## 3. Start the run (on the HPC)

```bash
bash hpc/go_q02.sh
```

The first time it installs everything and downloads about 9 GB into your scratch folder, then submits
the job. If it says it cannot find a scratch folder, run it as `WORK=/work3/s245109 bash hpc/go_q02.sh`
(use the scratch path DTU gave you). If the A100 queue is busy for long, `QUEUE=gpuv100 bash hpc/go_q02.sh`.

You can log out and turn off the VPN now. The job keeps running.

## 4. Check and fetch (later)

On the HPC: `bjobs` shows PEND (waiting), RUN, or nothing (finished). The log is in
`hpc/logs/q02_<id>.out`; its last line should be `q02 done`.

Then on your Mac, in the repo folder, with the VPN on:

```bash
bash hpc/fetch_q02.sh
```

It copies the results back and checks that the old English, Spanish, Russian and Mandarin numbers did
not change. If it prints "Q02 check passed", tell Claude to finish Q02. If it stops with an error, paste
the error to Claude.

## If something goes wrong

| what you see | what to do |
|---|---|
| `bsub not found` | You are on your Mac. Log in first (step 1). |
| `old 4-language code` | `git checkout main && git pull`, then step 3 again. |
| Job ends fast, log mentions `CUDA out of memory` | It got a 16 GB card. Rerun with `QUEUE=gpua100`. |
| `no CUDA GPU in this job` | The queue was not a GPU queue. Check `bqueues` and set `QUEUE=`. |
| `Disk quota exceeded` | The downloads went to home. Set `WORK=` to your scratch path. |
| Download slow or cut off | Rerun the same command; downloads resume where they stopped. |

# LoRA training on DTU HPC (Q08, Q09)

Set up once with `bash hpc/setup.sh` (above), then build the data (Q03, Q05, Q06) in `data/finetune/`.

## Which GPUs

`hpc/race.sh` submits one copy of a job to each of **gpua100, gpua40, gpul40s**. The first copy that starts
cancels the others. Checked on 2026-11-26:
- `gpuh100` refuses student accounts ("User cannot use the queue").
- `gpuv100` (even its 32 GB cards) and the interactive V100 nodes cannot run the project venv. Its torch
  2.15+cu132 has no kernels for V100 ("CUDA error: no kernel image is available for execution on the device").
- The interactive A100 queue `gpua100i` takes only interactive jobs (`bsub -I`), and those wait while you
  already hold an interactive session.
- All three batch queues have bf16, so training uses `--dtype bfloat16`.

## Commands

```bash
bash hpc/race.sh NAME 00:45 16 -- bash hpc/smoke.sh       # GPU smoke + timing (DATA=... for another data folder)
TARGET=lm LR=1e-4 SEED=0 WALL=04:00 bash hpc/train.sh     # one training run; resubmits itself until done
bjobs -a                                                    # status; logs in hpc/logs/NAME_<jobid>.out
.venv/bin/python -m scripts.collect_ft_runs ~/q02_work/runs # ft_sweep.csv, ft_runs.csv, the learning-rate pick
```

Runs land in `$WORK/runs/<target>_lr<lr>_s<seed>/`, where `WORK` defaults to `~/q02_work` (no scratch for
this account). Adapters are about 30–60 MB each and are never committed.
