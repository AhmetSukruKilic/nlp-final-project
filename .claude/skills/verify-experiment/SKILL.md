---
name: verify-experiment
description: Check a new or changed experiment script in scripts/ or module in src/ by running its tests and a real run, then confirming the outputs exist, are deterministic and agree with the established numbers. Use after writing or editing any script that computes or plots results in this project.
allowed-tools: [Read, Edit, Bash, Grep, Glob]
---

# Verify experiment

"Tests pass" is not enough here: a script can pass unit tests and still score the wrong thing.

## Steps

1. **Tests.** `.venv/bin/python -m pytest -q tests`. All must pass. A new pure function in `src/`
   needs its own test in `tests/` (see `tests/test_compare.py` for the style: small synthetic data with
   a known answer).
2. **Real run.** Run the script as its docstring says, smallest sensible settings first (one model,
   `dinov3_h`, which is cached locally). Run long jobs in the background. Paste the last lines of output.
3. **Outputs exist and are where they should be.** Each file the docstring promises is written, under
   `results/<user>/`. Open at least one figure with Read and look at it: labels readable, no empty
   panels, colours mean what the legend says.
4. **Agreement with known numbers.** If the script recomputes something already in `metrics.csv`
   (for example rank-1 share word image against photos), compare: it must match to two decimals for the
   same model, language and variant. A mismatch means the scoring differs; find out why before going on.
5. **Determinism.** Seeds come from arguments or `src/config.py` (`SEED`, `SAMPLE_SEED`). Run the
   cheap part twice and diff the CSV: identical.
6. **Docstring.** Top of file states the command line, what it writes, and which outputs are gitignored.
7. Then run `/verify-data-hygiene`.
8. Report `experiment: PASS` or `FAIL` with the command, its output, and each check.
