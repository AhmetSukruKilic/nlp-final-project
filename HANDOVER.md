# Handover

Date: 2026-11-19 (second session)
Branch: `feature/reproduction-pipeline` (never commit to `main`, merge from branches only)
Plan: `SPEC.md` (the authority) and `CONTEXT.md` (proposal, rewritten this session).

The project reproduces Gjolbye et al. 2026 (arXiv:2610.13252, "Vision Transformers Learn Word
Meaning from Images Alone", code: github.com/gjoelbye/vision-word-semantics) at small scale and
extends it to Chinese characters with a partial Spearman control for visual form.

## Key correction this session
The paper finds meaning structure only in DINOv3-H and DINOv3-7B (weaker in DINOv3-L). DINOv2,
MAE and DINOv3-B perform at the untrained ViT-B level. So DINOv3-H is now the main model, DINOv2-B
a negative control, CLIP-B a reference (not an upper bound), untrained ViT-B the baseline.
DINOv3 is loaded through timm's ungated copies (`vit_huge_plus_patch16_dinov3.lvd1689m`,
`vit_large_patch16_dinov3.lvd1689m`); the Meta HF access request is pending and not needed.

## Done
- [x] Handover bugs fixed (ModelSpec.dim, crc32 seeds, font path, permutation speed, imports)
- [x] Control image phase-randomizes the word patch (bg + glyphs), mean color re-matched after clipping
- [x] Embedding = final-block class token before the final norm (paper), verified for all loaders
- [x] Paper statistics: label shuffles within word-length terciles (2,000 perms, one-sided),
      binomial SE (retrieval), 80% vocabulary-subset SE (purity), untrained ViT-B comparison
      (`above_untrained` in metrics.csv)
- [x] Visual control: en relations handled, word-length control added, Unihan radicals (117/117)
- [x] Backgrounds: Imagenette val, 3 text images excluded (see `scripts/prepare_backgrounds.py`)
- [x] Pilot PASS; tests 15/15
- [x] English: dinov2_b, clip_b16, untrained_vitb embeddings (`results/embeddings/`, gitignored)
- [x] CONTEXT.md rewritten around DINOv3-H

## Running (started about 17:05 HKT)
`scripts/run_chain.sh`:
1. `run_all --models dinov2_b clip_b16 untrained_vitb dinov3_h --langs en` (DINOv3-H about 2 h)
2. same models `--langs zh`
3. adds `dinov3_l` for en and zh
Logs: `results/logs/run_en_dinov3h.log`, `run_zh.log`, `run_dinov3l.log`.
If interrupted, rerun the same commands; existing npz files are skipped.

## Early English results (centered, 12 bg x 8 settings)
CLIP-B well above untrained on every relation and category. DINOv2-B at the untrained level on
meaning (synonym 0.00, capital 0.07) but above on form (plural 0.30, pseudoword purity 0.14),
matching the paper. Visual control: DINOv2's relation signal disappears after SSIM; CLIP's survives.

## Next
- [ ] Read DINOv3-H en results vs paper (paper: noun purity 0.269, capital top-10 0.60)
- [ ] Read `results/metrics/visual_control_*_zh.json` (headline: any_relation, cosine, ssim+same_radical)
- [ ] Plots; optional cross-lingual stretch (SPEC 6.9)
- [ ] Report: state cut corners from SPEC section 11 honestly
- [ ] PR into `main` (ask the user first)

## Environment (not committed)
- `.venv` (python3.12) with requirements.txt incl. timm
- `data/fonts/` Noto Sans/Serif (notofonts) + Noto Sans/Serif SC (noto-cjk SubsetOTF)
- `data/unihan/Unihan_IRGSources.txt` from unicode.org Unihan.zip
- Imagenette extracted in the session scratchpad; rerun `prepare_backgrounds.py` if needed

## Working rules from the user
- Always work on a branch; merge to `main` only from branches.
- No AI attribution in commits or PRs.
- Keep token spend modest. Write a new handover if the budget gets near 90% used.
- Keep files local (not in OneDrive). No em dashes or en dashes in any output.
