# V01 — SPEC: fix the open method details
REPO: this · Depends: — · Status: blocked (owner confirms ADR-VC02 to VC09)
Read first: STATE.md, REFERENCE.md, then this.

## Goal
Owner's ask:

> use sepearete jobs for agents skills for gwen lora also add that plan to repo alsp using sub agents create ledger for all these tasks if you think ledger is not worth just create a md plan for that task

Implements: `SPEC.md` Part V (route agreement, :261-307), "Polysemy mini-test" (:309-314) and V+2 (:334-339),
method details only.

The project writes every method detail into SPEC before the run that produces numbers. SPEC leaves gaps
in all three pieces; ADR-VC02 to VC09 fill them. This task copies the **confirmed** ADRs into SPEC in the
"Details fixed 2026-MM-DD, before the run:" style of V+1 and V+3. The runs themselves are V04, V06, V07.

## Before / After

| | Today | After this task |
|---|---|---|
| A reader asks "which 500 words?" | SPEC says "500 English words from the paper's vocabulary"; no such file in the repo | SPEC names the file, commit, filter and seeded draw |
| A reader asks "where are the agreement numbers?" | SPEC says columns of `vlm_layers.csv`, which never had them | SPEC names `vlm_agreement.csv` and its columns |
| A reader asks how V+2 is scored | "logit difference of the first sub-tokens", no pairs, prompt, n or baseline | pairs, photo, questions, languages, margin, n, flip, baseline all stated |
| A reader asks which polysemy words | six words, three of which have no second-sense photos | crane, tank, pitcher with ImageNet indices; why the other three are out |

**Unchanged on purpose:** every built section of SPEC (Part I, minimal V, V+1, V+3, V+4, V+5), Part F if
Q01 added it, the priority table, "Out of scope".

## Non-negotiables
- Write only ADRs that the owner has confirmed (a later "confirmed" entry in `DECISIONS.md`, or the user's
  message this session). For any unconfirmed one: leave its SPEC part untouched, set this row to `blocked`.
- Do not run any model in this task.
- Do not edit `SPEC.md` while qwen-lora Q01 or Q14 is `in_progress` (check `.ledgers/qwen-lora/STATE.md`).

## Context (anchors)
- `SPEC.md`
  - :97-98 status line ("V in full, V+ …, polysemy mini-test not built yet") — leave for V08.
  - :279-281 "Concepts and languages … Route agreement (below) uses 500 English words from the paper's
    vocabulary" — add the source after it.
  - :285-288 the route agreement bullet — add the method details of ADR-VC03.
  - :295-297 Output line (`vlm_layers.csv` with `shared_nn, cka`) — amend per ADR-VC04.
  - :298-299 New code line — add `scripts/run_agreement.py`, `src/paper_vocab.py`.
  - :309-314 Polysemy — add "Details fixed …" per ADR-VC08, VC09.
  - :334-339 V+2 — add "Details fixed …" per ADR-VC05, VC06, VC07; add the script name
    `scripts/run_patching.py` and extra columns `model, condition, ci_low, ci_high, n_excluded`.
- `.ledgers/vlm-completion/DECISIONS.md` — the text to copy (keep SPEC's plain style; numbers and
  names exactly as in the ADRs).
- Style model: SPEC V+1 :325-333 and V+3 :345-366 ("Details fixed 2026-11-22, before the run: …").

## Files touched
- `SPEC.md` — edit

## Steps
- [ ] Check `DECISIONS.md` and the user's message: list which of ADR-VC02, 04, 05, 06, 07, 08, 09 are
      confirmed. Stop with `blocked` if none is.
- [ ] Part V: after "paper's vocabulary", add the source (`data/paper_vocabulary.tsv`, copied from
      `lexicon/vocabulary.tsv` of github.com/gjoelbye/vision-word-semantics at commit `0651a533`, MIT;
      rows outside `brands` and `pseudowords`; 500 drawn with `SEED` = 0) — ADR-VC02.
- [ ] Part V agreement bullet: centering, cosine, self excluded, k = 10, CKA via Gram matrices, 1,000 row
      shuffles of the `text` set, one-sided p, both read-outs, NaN for constant layers — ADR-VC03.
- [ ] Part V output and new-code lines: `vlm_agreement.csv` (`model, readout, layer, lang, n, k, shared_nn,
      shared_nn_null, shared_nn_p, cka, cka_null, cka_p`), `vlm_agreement.png`, `scripts/run_agreement.py`,
      `src/paper_vocab.py`; say `vlm_layers.csv` keeps the 50-concept rows — ADR-VC04.
- [ ] V+2: "Details fixed <today>, before the run:" with pairs, photo, questions (quoted), languages, layers,
      margin, n, `logit_diff_mean`, `flip_share`, bootstrap interval, `condition = word | other` with the
      phrase "a third concept", script `scripts/run_patching.py` — ADR-VC05, 06, 07.
- [ ] Polysemy: "Details fixed <today>, before the run:" with crane 134 / 517 (`crane2` in the parquet
      copy), tank 847 / 639 (tank suit, proxy), pitcher 725 / 981 (ballplayer, proxy); why mouse, nail, bat
      are out; candidates, centering, models, VLM layer 36; script `scripts/run_polysemy.py` — ADR-VC08, 09.
- [ ] Read the diff once: no built section changed (`git diff SPEC.md`).

## Definition of done
- Every confirmed proposed ADR is stated in SPEC so a stranger could run it without `DECISIONS.md`.
- `git diff SPEC.md` touches only lines inside Part V (:261-307), Polysemy (:309-314) and V+2 (:334-339).

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
t = open("SPEC.md", encoding="utf-8").read()
need = ["vlm_agreement.csv", "paper_vocabulary.tsv", "0651a533", "run_agreement.py",
        "run_patching.py", "a third concept", "crane2", "tank suit", "ballplayer", "run_polysemy.py"]
missing = [s for s in need if s not in t]
assert not missing, f"missing in SPEC.md: {missing}"
print("SPEC ok:", len(need), "details present")
EOF
```

Expected: tests pass, then `SPEC ok: 10 details present`. (If only some ADRs were confirmed, the task is
not done; it stays `blocked` with the missing ones named in STATE.md.)

## Notes
