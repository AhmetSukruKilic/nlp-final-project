# Old plans (out of scope)

Moved out of `.ledgers/` on 2026-11-26 by team decision: the project answers how a model trained on images only
links written words to their meaning (Gjølbye et al.). Qwen2.5-VL was trained with text and OCR data, so these
plans cannot answer that. They are kept unchanged as a record; do not execute them.

- `qwen-lora/` and `qwen-lora-1-gate/` to `qwen-lora-4-eval/`: the LoRA fine-tune of Qwen2.5-VL-3B (Q01–Q16).
  Work done on branch `qwen-lora/hpc-build` (not merged) stays there.
- `vlm-completion/`: the rest of Part V (V01–V08); nothing was started.

The crosslang ledger's Qwen tasks (C04–C06, C11–C13) are retired in place: `.ledgers/crosslang-cosine/` ADR-XL18.
