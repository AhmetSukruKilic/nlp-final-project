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
- [x] English: dinov2_b, clip_b16, untrained_vitb embeddings (gitignored, per user)
- [x] Team setup: `scripts/setup.sh` (env, fonts, Unihan, backgrounds, model prefetch), per-person
      results in `results/<git user.name>/` (see README "Working as a team")
- [x] CONTEXT.md rewritten around DINOv3-H

## Running on Ahmet's machine (started about 17:05 HKT)
Chain (an earlier copy of `scripts/run_chain.sh`):
1. `run_all --models dinov2_b clip_b16 untrained_vitb dinov3_h --langs en` (DINOv3-H about 2 h)
2. same models `--langs zh`
3. adds `dinov3_l` for en and zh
It writes through temporary symlinks `results/{embeddings,metrics,figures,logs,pilot}` ->
`results/ahmetsukrukilic/...`. Remove the symlinks once the chain is done. `metrics/` and
`figures/` for ahmetsukrukilic are committed only after the chain finishes (earlier numbers used
an SE that was later fixed). If interrupted: `bash scripts/run_chain.sh` resumes (npz skipped).

## For teammates
`bash scripts/setup.sh`, then `run_pilot`, then `bash scripts/run_chain.sh`. Same code, vocab and
background manifest give identical images, so results across machines should match up to
GPU floating-point noise; that is a useful cross-check. Split the work if compute is short, e.g.
one person runs `--models dinov3_h --langs zh` while another runs `dinov3_l`.

## Early English results (centered, 12 bg x 8 settings)
CLIP-B well above untrained on every relation and category. DINOv2-B at the untrained level on
meaning (synonym 0.00, capital 0.07) but above on form (plural 0.30, pseudoword purity 0.14),
matching the paper. Visual control: DINOv2's relation signal disappears after SSIM; CLIP's survives.

## Next
- [ ] Read DINOv3-H en results vs paper (paper: noun purity 0.269, capital top-10 0.60)
- [ ] Read `results/<user>/metrics/visual_control_*_zh.json` (headline: any_relation, cosine, ssim+same_radical)
- [ ] Plots; optional cross-lingual stretch (SPEC 6.9)
- [ ] Report: state cut corners from SPEC section 11 honestly
- [ ] PR into `main` (ask the user first)

## Environment (not committed, `scripts/setup.sh` recreates all of it)
- `.venv` (python3.12) with requirements.txt incl. timm
- `data/fonts/` Noto Sans/Serif (notofonts) + Noto Sans/Serif SC (noto-cjk SubsetOTF)
- `data/unihan/Unihan_IRGSources.txt` from unicode.org Unihan.zip
- `data/backgrounds/bg_*.png` from Imagenette val (exact files in the committed manifest)
- model weights in `~/.cache/huggingface` (CLIP-B, DINOv2-B, timm DINOv3-L/H)

## Working rules from the user
- Always work on a branch; merge to `main` only from branches.
- No AI attribution in commits or PRs.
- Keep token spend modest. Write a new handover if the budget gets near 90% used.
- Keep files local (not in OneDrive). No em dashes or en dashes in any output.
