# Q16 — Stage diagnostic on the six adapters
REPO: this · Depends: Q10, Q12, Q15 (1-gate), C11 (crosslang-cosine) · Status: todo
Read first: this ledger's STATE.md, `.ledgers/qwen-lora/REFERENCE.md`, then this.

## Goal
Owner's ask:

> we are not sure whether different languages embeded similar or generator (eg embedding->text or embeding->image difusion model) actually understand different embeddings did you understand. So we are trying to debug it
> we can check cosine similarity for embeddings what do you think

> so based on these how do we need to update @.ledgers/qwen-lora/ ledger

Q15 showed where each language loses its signal in the base model. This task runs the same diagnostic on
the six adapters and says at which stage each run changed the score (ADR-QL13): if run A (LM LoRA) helps,
S0–S2 must stay as in base and the gain must appear in S3/S4; if run B (vision LoRA) helps, it must show
from S1 or S2 on. Anything else is a finding to report, not to explain away.

## Before / After

| | Today | After this task |
|---|---|---|
| "Run A improved Spanish — where?" | Unknown | `vlm_stages_compare.csv`: per stage, language, pair: base, lm, vision (mean of 3 seeds), difference vs base with 95% interval |
| Check that run A left the vision side alone | Assumed | S0–S2 of `lm_seed*` equal base exactly (LM LoRA cannot change the vision tower) — asserted |
| Per-adapter tables | — | `vlm_stages_{tag}.csv` for the 6 tags |

**Unchanged on purpose:** `vlm_stages.csv` (base, from Q15), Q12's `ft_compare.csv`, scoring code.

## Non-negotiables
- Same columns as Q15, including the four cosine columns, so a gain can be read as "right pairs moved
  closer" or "wrong pairs moved apart".
- Same extraction as the base model (ADR-QL16): build `VLM(adapter=...)` (Q10) and pass it to
  `src.qwen_states.vision_states` / `lm_states` (crosslang-cosine C11). Never write a second extraction.
- Same script, same scorer as Q15: `scripts/run_stages.py --adapter PATH --tag TAG`, loading through
  `VLM(adapter=...)` from Q10 (merge, then hooks).
- S3/S4 for an adapter come from Q12's tagged outputs (`vlm_qwen25_vl_3b_{tag}.npz` or the tagged layer CSV,
  `vlm_behaviour_summary_{tag}.csv`), which is why Q12 is a dependency.
- Sanity assertion: for every `lm_seed*` tag, S0–S2 vectors equal base's to float tolerance. If not, the
  adapter touched the vision side and Q07/Q10 have a bug — stop and report.
- Differences vs base: paired bootstrap over the 50 concepts, seeds pooled per concept (same method as Q12).

## Context (anchors)
- `scripts/run_stages.py`, `src/vlm_stages.py` (Q15).
- `src/vlm.py` `VLM(adapter=...)`, `src/outputs.py` `tagged` (Q10).
- `results/<user>/adapters/{lm,vision}_seed{0,1,2}/` (Q09).
- Q12's tagged outputs and its pooling/paired-difference helpers in `src/ft_compare.py` (reuse
  `pooled_ci`, `paired_diff_ci` if Q12 is merged; otherwise write them here and note it).

## Files touched
- `scripts/run_stages.py` — edit (`--adapter`, `--tag`; `--adapter` without `--tag` refused)
- `src/vlm_stages.py` — edit (`compare_stages(base, tagged) -> DataFrame`)
- `tests/test_vlm_stages.py` — edit
- `results/<user>/core/vlm_stages_{tag}.csv` for the 6 tags — create
- `results/<user>/core/vlm_stages_compare.csv`, `vlm_stages_compare.png` — create

## Steps
- [ ] Add `--adapter/--tag` (reuse `src.outputs.tagged` for names).
- [ ] Tests: tagged names; `compare_stages` on synthetic base/adapter tables gives zero difference for
      identical inputs and the right sign otherwise; the lm-side assertion fires on a vision change
      (negative case).
- [ ] Run the 6 adapters (vision passes on the Mac, about 5 min each; or `hpc/eval.lsf MODE=stages` if
      added — then also list `hpc/eval.lsf` in Files touched).
- [ ] Build `vlm_stages_compare.csv` and the figure (per language: base, lm, vision across S0 → S4).
- [ ] In `## Notes`: compare with Q15's written prediction, language by language.

## Definition of done
- Compare table and figure exist for all 7 languages; the lm-side S0–S2 assertion passed.

## Verification
```bash
.venv/bin/python -m pytest -q tests && .venv/bin/python - <<'EOF'
import pandas as pd
from src.config import CORE_DIR
c = pd.read_csv(CORE_DIR / "vlm_stages_compare.csv")
assert set(c.stage) == {"S0", "S1", "S2", "S3", "S4"} and set(c.lang.dropna()) >= {"en", "es", "fr", "ru", "ar", "ja", "zh"}
lm = c[(c.model == "lm") & c.stage.isin(["S0", "S1", "S2"])]
assert (lm.diff_vs_base.abs() < 1e-9).all(), "LM LoRA changed the vision side"
for t in [f"{m}_seed{s}" for m in ("lm", "vision") for s in range(3)]:
    assert (CORE_DIR / f"vlm_stages_{t}.csv").exists(), t
print(c[c.pair == "pixels_photo"].pivot_table(index=["lang", "stage"], columns="model", values="top1").round(2))
EOF
```

Expected: tests pass; a table of base / lm / vision rank-1 per language and stage.

## Notes
