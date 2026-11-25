# V08 — Write-up: FINDINGS, results page, SPEC and HANDOVER status
REPO: this · Depends: V04, V06, V07 · Status: todo
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: `SPEC.md` "Order and split" rule 3 (:390, "Each part adds its table to `FINDINGS.md` and one
section to the results page") for Part V route agreement, V+2 and the polysemy mini-test; Part V "Done
when" (:306-307).

The only task in this ledger that edits shared prose and the site. It turns `vlm_agreement.csv`,
`vlm_patching.csv` and `polysemy.csv` into report-ready sections, with numbers traced to the CSVs.

## Before / After

| | Today | After this task |
|---|---|---|
| A reader of `FINDINGS.md` §7 | "route agreement (shared neighbours, CKA) on 500 words is not done yet" | that sentence replaced by a pointer to the new agreement section with its table |
| `FINDINGS.md` | sections 1–10 | three new numbered sections (agreement, V+2 patching, polysemy), each with table, bullets, limits |
| `site/index.html` | Part V panel only | Part V panel gains a route-agreement chart; new panels for patching and polysemy (hidden if the CSV is missing) |
| `SPEC.md` status line (:97-98) and V+2 / polysemy headings | "not built yet" | "(built 2026-MM-DD)" for V in full, V+2, polysemy |
| `HANDOVER.md` | no mention | one dated row in "What changed" and three headline lines |

**Unchanged on purpose:** FINDINGS sections 1–10 except the one §7 limits sentence; every number already
published; the Part I scoreboard and existing site panels; SPEC method text (V01 wrote it).

## Non-negotiables
- Every number comes from a CSV row and passes the `verify-findings` skill. Comparisons cite 95% intervals
  (patching) or the shuffled mean and p (agreement); polysemy is called an illustration (3 words).
- Do not start while qwen-lora Q02, Q04, Q08 or Q14 is `in_progress` (shared files, REFERENCE.md
  cross-ledger map). If Q14 has added a FINDINGS section 11, number these after it.
- Do not claim causality beyond what V+2 measures (a flip of the next-token preference at one position).
- The site must still build from a checkout where the three new CSVs are missing (loaders return `None`).

## Context (anchors)
- `FINDINGS.md` — §7 :181-265 (limits sentence :262-265), §8 :267, §9 :302, §10 :339, "What this means" :366,
  "What this does not show" :378, "Next" :391, "Reproduce" :400 (add the three commands).
- `scripts/build_site.py` — `vlm()` :44-60 (loader pattern), `main` :63-75 (`data["vlm"] = vlm()` :68).
- `site/template.html` — `#vlmPanel` :202-211, JS :416-426 (`lineChart`, `keyRow`, `--l-<lang>` colours);
  `/*DATA*/` exactly once.
- `SPEC.md` — status :97-98, priority table :115, V+2 heading :334, polysemy heading :309.
- `HANDOVER.md` — "What changed today" :9, table rows :12-24 (last row 10).
- Results: `results/<user>/core/vlm_agreement.csv|png`, `vlm_patching.csv|png`, `vlm_patching_meta.json`,
  `polysemy.csv`; task Notes of V04, V06, V07.

## Files touched
- `FINDINGS.md` — edit
- `scripts/build_site.py` — edit (loaders `agreement()`, `patching()`, `polysemy()`)
- `site/template.html` — edit
- `site/index.html` — regenerated
- `SPEC.md` — edit (status lines only)
- `HANDOVER.md` — edit
- `README.md` — edit (Layout: one line naming the three new scripts and modules)

## Steps
- [ ] Read the Notes of V04, V06, V07 and the three CSVs.
- [ ] FINDINGS: agreement section (table: layers 0, 6, 12, 18, 24, 28, 32, 34, 36 x read-out, shared NN and
      CKA with shuffled mean; n = 500; p), patching section (flip share and interval by layer for 4 languages,
      `word` vs `other`; n per language), polysemy section (rank table, proxies marked). Replace the §7
      "not done yet" clause; add the commands to "Reproduce".
- [ ] `build_site.py`: three loaders returning `None` when the CSV is missing; add them to `data`.
- [ ] `template.html`: agreement chart inside `#vlmPanel` (or a sub-section), a patching panel (line chart per
      condition) and a polysemy table panel; hidden when data is `None`.
- [ ] `.venv/bin/python -m scripts.build_site`; open `site/index.html` sections (read the HTML around the new
      ids) and check numbers against the CSVs.
- [ ] SPEC status line and headings: "(built <date>)"; HANDOVER row and headlines; README layout line.
- [ ] Run `verify-findings`, then check `git status --porcelain` (no `*.npz`, weights, `.env` or caches staged).

## Definition of done
- Each new FINDINGS number matches its CSV at the precision shown; `verify-findings` PASS.
- The site builds with and without the new CSVs.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.build_site && .venv/bin/python - <<'EOF'
from pathlib import Path
f = Path("FINDINGS.md").read_text(encoding="utf-8")
assert "is not done yet" not in f, "Part V limits sentence still says agreement is not done"
for s in ["vlm_agreement.csv", "vlm_patching.csv", "polysemy.csv", "run_agreement", "run_patching", "run_polysemy"]:
    assert s in f, s
html = Path("site/index.html").read_text(encoding="utf-8")
assert html.count('"agreement":') == 1 and html.count('"patching":') == 1 and html.count('"polysemy":') == 1
assert "polysemy mini-test not built yet" not in Path("SPEC.md").read_text(encoding="utf-8"), "SPEC status line not updated"
print("write-up ok")
EOF
```

Expected: tests pass, `site/index.html (… KB)`, `write-up ok`. Then the `verify-findings` report: PASS.

## Notes
