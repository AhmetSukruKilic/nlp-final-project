"""Tiny end-to-end sanity pilot. Must PASS before scaling up (SPEC.md section 8)."""

from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from src.backgrounds import load_backgrounds
from src.config import DATA_DIR, FONTS, FONT_SIZES, COLOR_SCHEMES, RESULTS_DIR, RenderSetting
from src.embed import load_encoder, pick_device
from src.render import render_clean_bitmap, render_pair
from src.vocab import load_vocab

PILOT_WORDS = ["big", "large", "hot", "cold", "dog", "cat", "France", "Paris", "book", "books"]
PILOT_ZH_PAIR = ("大", "巨")


def main() -> None:
    out_dir = RESULTS_DIR / "pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"checks": []}

    def check(name: str, ok: bool, detail: str = "") -> None:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name} {detail}")
        report["checks"].append({"name": name, "status": status, "detail": detail})

    backgrounds = load_backgrounds(DATA_DIR / "backgrounds", n=2)
    sans_en, _ = FONTS["en"]
    size_en = FONT_SIZES["en"][0]
    settings = [
        RenderSetting(font_path=sans_en, font_size=size_en, fill=COLOR_SCHEMES[0][0], stroke=COLOR_SCHEMES[0][1]),
        RenderSetting(font_path=sans_en, font_size=size_en, fill=COLOR_SCHEMES[1][0], stroke=COLOR_SCHEMES[1][1]),
    ]

    # --- CJK rendering smoke test ---
    sans_zh, _ = FONTS["zh"]
    size_zh = FONT_SIZES["zh"][0]
    zh_setting = RenderSetting(font_path=sans_zh, font_size=size_zh, fill=COLOR_SCHEMES[0][0], stroke=COLOR_SCHEMES[0][1])
    for ch in PILOT_ZH_PAIR:
        render_pair(backgrounds[0], ch, zh_setting, seed=1)  # smoke test: must not raise
    # U+E000 (private use) is absent from Noto Sans SC, so it renders as .notdef
    notdef_bitmap = render_clean_bitmap(chr(0xE000), sans_zh, 48)
    zh_bitmaps = [render_clean_bitmap(ch, sans_zh, 48) for ch in PILOT_ZH_PAIR]
    not_tofu = all(not np.array_equal(notdef_bitmap, b) and (b < 128).any() for b in zh_bitmaps)
    distinct = not np.array_equal(zh_bitmaps[0], zh_bitmaps[1])
    check("zh_glyph_not_tofu", not_tofu and distinct, f"{''.join(PILOT_ZH_PAIR)} differ from .notdef and each other")

    # --- grid image ---
    rows = []
    for w in PILOT_WORDS:
        word_img, ctrl_img = render_pair(backgrounds[0], w, settings[0], seed=99)
        rows.append(np.hstack([word_img, ctrl_img]))
    grid = np.vstack(rows)
    Image.fromarray(grid).save(out_dir / "grid.png")

    # --- bbox identity / control-not-noop checks ---
    from src.render import render_word

    word_img, bbox = render_word(backgrounds[0], "big", settings[0], seed=5)
    _, ctrl_img = render_pair(backgrounds[0], "big", settings[0], seed=5)
    x0, y0, x1, y1 = bbox
    mask = np.ones(word_img.shape[:2], dtype=bool)
    mask[y0:y1, x0:x1] = False
    outside_equal = np.array_equal(word_img[mask], ctrl_img[mask])
    inside_differs = not np.array_equal(word_img[y0:y1, x0:x1], ctrl_img[y0:y1, x0:x1])
    check("control_matches_outside_bbox", outside_equal)
    check("control_differs_inside_bbox", inside_differs)

    word_mean_color = word_img[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
    ctrl_mean_color = ctrl_img[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
    color_diff = np.abs(word_mean_color - ctrl_mean_color).max()
    check("control_patch_mean_color_close", color_diff < 2.0, f"max channel diff={color_diff:.3f}")

    # --- determinism ---
    word_img2, ctrl_img2 = render_pair(backgrounds[0], "big", settings[0], seed=5)
    check("deterministic_rendering", np.array_equal(word_img, word_img2) and np.array_equal(ctrl_img, ctrl_img2))

    # --- embeddings sanity + throughput ---
    vocab = load_vocab(DATA_DIR / "vocab_en.json")
    pilot_words = [w for w in PILOT_WORDS]
    word_idx = {w: vocab.index()[w] for w in pilot_words if w in vocab.index()}

    device = pick_device()
    encoder = load_encoder("clip_b16", device)

    # direction per word averaged over 2 backgrounds x 2 settings (pilot scale)
    word_imgs = []
    ctrl_imgs = []
    owner = []
    t0 = time.time()
    for wi_idx, w in enumerate(pilot_words):
        for b_idx, bg in enumerate(backgrounds):
            for s_idx, st in enumerate(settings):
                seed = zlib.crc32(f"en|{w}|{b_idx}|{s_idx}".encode("utf-8"))
                wi, ci = render_pair(bg, w, st, seed=seed)
                word_imgs.append(wi)
                ctrl_imgs.append(ci)
                owner.append(wi_idx)
    render_elapsed = time.time() - t0
    owner_arr = np.array(owner)

    encoder(np.stack(word_imgs[:4]))  # warmup, excluded from timing
    t0 = time.time()
    w_all = encoder(np.stack(word_imgs))
    c_all = encoder(np.stack(ctrl_imgs))
    embed_elapsed = time.time() - t0

    w_emb = np.stack([w_all[owner_arr == i].mean(axis=0) for i in range(len(pilot_words))])
    c_emb = np.stack([c_all[owner_arr == i].mean(axis=0) for i in range(len(pilot_words))])
    np.savez(
        out_dir / "pilot_embeddings.npz",
        words=np.array(pilot_words, dtype="<U32"),
        word_mean=w_emb,
        ctrl_mean=c_emb,
        direction=w_emb - c_emb,
    )

    finite = np.isfinite(w_emb).all() and np.isfinite(c_emb).all()
    check("embeddings_finite", finite)
    check("embeddings_shape", w_emb.shape == (len(pilot_words), encoder.dim), str(w_emb.shape))

    cos = (w_all * c_all).sum(axis=1) / (np.linalg.norm(w_all, axis=1) * np.linalg.norm(c_all, axis=1))
    mean_cos = float(cos.mean())
    check("control_not_noop", mean_cos < 0.99, f"mean cos(word,ctrl)={mean_cos:.4f}")
    check("control_not_wildly_off_distribution", mean_cos > 0.3, f"mean cos(word,ctrl)={mean_cos:.4f}")

    n_images_pilot = len(word_imgs) + len(ctrl_imgs)
    total_elapsed = render_elapsed + embed_elapsed
    throughput = n_images_pilot / total_elapsed if total_elapsed > 0 else float("inf")

    full_n_words = 265 + 117
    full_n_images = full_n_words * 96 * 2
    n_models = 2
    est_seconds = full_n_images * n_models / throughput if throughput > 0 else float("inf")
    est_minutes = est_seconds / 60

    print(f"throughput: {throughput:.1f} images/s (render+embed, clip_b16, device={device})")
    print(f"estimated full run: {est_minutes:.1f} min for {n_models} models")
    decision = "use --n-bg 8 (64 samples/word)" if est_minutes > 45 else "proceed with --n-bg 12 (default)"
    print(f"decision rule: {decision}")

    report["throughput_images_per_sec"] = throughput
    report["estimated_full_run_minutes"] = est_minutes
    report["decision"] = decision
    report["device"] = device

    try:
        import torch

        if device == "mps":
            report["peak_memory_bytes"] = torch.mps.driver_allocated_memory()
        elif device == "cuda":
            report["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
    except Exception as e:  # pragma: no cover
        report["peak_memory_error"] = str(e)

    (out_dir / "pilot_report.json").write_text(json.dumps(report, indent=2))
    print(f"\npilot report written to {out_dir / 'pilot_report.json'}")

    all_pass = all(c["status"] == "PASS" for c in report["checks"])
    if not all_pass:
        raise SystemExit("PILOT FAILED - fix issues above before scaling up")
    print("\nALL PILOT CHECKS PASSED")


if __name__ == "__main__":
    main()
