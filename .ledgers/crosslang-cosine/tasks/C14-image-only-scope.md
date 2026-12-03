# C14 — Image-only scope: take Qwen out of FINDINGS, SPEC and the results page
REPO: this · Depends: — · Status: done
Read first: STATE.md, ADR-XL18, then this.

## Goal
Owner's ask:

> we think that using qwen isnt fair because it was also trained with the text but what paper says is how an image model can understand text
> okay kinda we wanna remove all the finetuning and qwen part since it is going out of scope

Answers: "Everything Qwen"; "Retire, keep history"; the owner tells Uffe (no message to HPC).

## Before / After

| | Before | After |
|---|---|---|
| FINDINGS | Sections 7–11 include Part V, V+1, V+3, the VLM row of V+4, the Qwen text path | Scope note at the top; sections 7 (fonts, Part I models only) and 8 (DINOv3-H across languages and its pictures) |
| SPEC | Part V, V+, X describe Qwen work as planned | Dated scope note at the top and at V, V+, X; one Out-of-scope line |
| Results page | VLM panel; crosslang flow figure and Qwen rows | No VLM panel; crosslang table with the DINOv3-H picture path and the Part I references only |

**Unchanged on purpose:** all code and committed results (history kept); Uffe's qwen-lora ledgers; the
word-vectors and zeroshot-layers ledgers (image-only models, in scope).

## Files touched
- `FINDINGS.md`, `SPEC.md`, `scripts/build_site.py`, `site/template.html`, `site/index.html` — edit
- `.ledgers/crosslang-cosine/{DECISIONS.md, STATE.md, tasks/C13-*, tasks/C14-*}`
- `.ledgers/vlm-completion/{DECISIONS.md, STATE.md}` — whole ledger retired (all Qwen, nothing started)

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python -m scripts.build_site && ! grep -n -i "qwen" FINDINGS.md | grep -v "^[0-9]:\|^1[0-2]:"
```

## Notes
- 2026-11-26. Every number in the new section 8 traced to the C03/C07/C08 CSVs (verify-findings). Page checked
  in headless Chrome: no visible "Qwen", "VLM" or "reply"; crosslang table shows 6 rows (picture path, references).
