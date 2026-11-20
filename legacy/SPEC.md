# SPEC: Do Vision Transformers Read Meaning or Form? A Scoped Reproduction of Gjølbye et al. (2026) with a Chinese Extension

## 1. Framing

**Reproduced.** We reproduce the core protocol of Gjølbye et al. (2026, arXiv:2610.13252) at small scale. Words are rendered onto natural photo backgrounds. Each rendering is paired with a matched control image in which the glyphs are replaced by a Fourier-phase-randomized patch. A frozen ViT embeds both images, and each word's *direction* is the mean (word minus control) embedding difference. Directions are centered, and semantic structure is measured with top-10 nearest-neighbor retrieval of relation partners and with category neighbor purity. Models: DINOv2-base (paper reports near-chance) and CLIP ViT-B/16 (language-supervised; paper reports strong structure). The original course proposal cited WordSim-353 / Spearman / analogy benchmarks, but the paper does not use those. The paper's claims are stated in terms of control-subtracted directions plus retrieval/purity, so reproducing the paper means reproducing this protocol.

**Extended.** The identical pipeline is run on a hand-curated Chinese vocabulary of single characters (synonyms, antonyms, categories).

**Novel.** Chinese characters share visual components (radicals) that partly correlate with meaning (犭 animals, 月 body parts, 木 trees). We (a) add *radical decoys*, characters that share a category's radical but not its meaning, and measure whether they intrude into category neighborhoods; and (b) compute a pair-level partial Spearman correlation between semantic relatedness X and model similarity Y, controlling for visual similarity Z (bitmap SSIM, same-radical). This separates "the model groups by form" from "the model groups by meaning", which the paper does not test for logographic scripts.

## 2. Repository layout

```
nlp-final-project/
  SPEC.md  README.md  CONTEXT.md
  requirements.txt
  data/
    backgrounds/            bg_00.png .. bg_11.png, manifest.json
    fonts/                  NotoSans-Regular.ttf, NotoSerif-Regular.ttf,
                            NotoSansSC-Regular.ttf, NotoSerifSC-Regular.ttf
    unihan/                 Unihan_IRGSources.txt (optional, for same-radical control)
    vocab_en.json
    vocab_zh.json
  src/
    __init__.py
    config.py               all constants (sizes, seeds, model ids)
    vocab.py                load + validate vocab JSON
    backgrounds.py          load/prepare backgrounds
    render.py               word image, control image, clean bitmap
    embed.py                model loading, batched embedding, direction vectors
    evaluate.py             centering, kNN, retrieval, purity, permutation, standard errors
    chinese_visual_control.py   SSIM, radicals, partial correlation (works for en too)
    plots.py                bar charts
  scripts/
    prepare_backgrounds.py
    run_pilot.py
    run_all.py
  tests/
    test_render.py
    test_evaluate.py
  results/
    pilot/  embeddings/  metrics/  figures/
```

`results/embeddings/` and `data/backgrounds/*.png` are git-ignored if large; `manifest.json` is committed.

## 3. Dependencies and models

`requirements.txt`:
```
torch>=2.2
transformers>=4.45
numpy>=1.26
pillow>=10.0
scipy>=1.11
scikit-image>=0.22
pandas>=2.1
matplotlib>=3.8
pytest>=8.0
```

| key | HF checkpoint | class | embedding | D |
|---|---|---|---|---|
| `dinov2_b` | `facebook/dinov2-base` | `transformers.AutoModel` | `hidden_states[-1][:, 0]` (final-block CLS, **before** final `layernorm`) | 768 |
| `clip_b16` | `openai/clip-vit-base-patch16` | `transformers.CLIPVisionModel` | `hidden_states[-1][:, 0]` (CLS **before** `post_layernorm`, **no** `visual_projection`) | 768 |
| `dinov3_h` (**main SSL model**) | `facebook/dinov3-vith16plus-pretrain-lvd1689m` | `transformers.AutoModel` | `hidden_states[-1][:, 0]` | 1280 |
| `dinov3_l` | `facebook/dinov3-vitl16-pretrain-lvd1689m` | `transformers.AutoModel` | `hidden_states[-1][:, 0]` | 1024 |
| `untrained_vitb` | random-init `ViTModel` (ViT-B/16 config, seed 0) | `transformers.ViTModel` | `hidden_states[-1][:, 0]` | 768 |
| `dinov3_b` (optional) | `facebook/dinov3-vitb16-pretrain-lvd1689m` | `transformers.AutoModel` | `hidden_states[-1][:, 0]` | 768 |

Embedding choice follows the paper (arXiv 2610.13252v1): "final transformer block, before the final layer norm", class token, no projection head, no unit normalization before subtraction. Verified in code that `layernorm(hidden_states[-1][:, 0]) == pooler_output` for both models.

**Model roles (revised after re-reading the paper).** Only the two largest DINOv3 models (H, 7B) show meaning structure in the paper; DINOv3-L is weaker; DINOv3-B, DINOv2-B/L/G and MAE sit at the untrained-ViT level. So DINOv3-H is the main self-supervised model, DINOv3-L a scale reference, DINOv2-B a negative control, CLIP-B a language-supervised reference (not an upper bound), and the untrained ViT-B the baseline. DINOv3-7B is out of scope for local compute. DINOv3 is gated on Hugging Face (accept the license, `hf auth login`). Expected cost: about 10x a ViT-B per image.

Preprocessing: images are rendered at 224×224 and fed **without** the processors' resize/center-crop (DINOv2's processor would resize to 256 and crop away text near edges). Convert to float in [0,1] and normalize per model:
- DINOv2/DINOv3: mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225)
- CLIP: mean (0.48145466, 0.4578275, 0.40821073), std (0.26862954, 0.26130258, 0.27577711)

224 is divisible by 14 and 16, so both models see a full patch grid. Inference: `torch.no_grad()`, float32, batch size 64, device chosen as `mps` > `cuda` > `cpu`.

## 4. Rendering design (simplified from the paper)

| parameter | paper | ours |
|---|---|---|
| backgrounds | 96 ImageNet val images | **12** |
| typographic settings | 24 | **8** = 2 fonts × 2 sizes × 2 color schemes |
| images per word | word + control per (bg, setting) | 96 word + 96 control |

- **Fonts.** en: Noto Sans, Noto Serif. zh: Noto Sans SC, Noto Serif SC (all OFL, from Google Fonts).
- **Sizes (px).** en (36, 52); zh (48, 72). If the text bbox width exceeds `MAX_TEXT_WIDTH = 200`, decrease font size by 2 px until it fits (affects long words such as "chrysanthemum").
- **Color schemes.** (fill, stroke) = (white, black) and (black, white), `STROKE_WIDTH = 2`. The stroke keeps text legible on any background.
- **Position.** Centered, plus a seeded uniform jitter of ±`JITTER_PX = 24` px in x and y, clamped so the bbox stays inside the canvas.
- **Seeding.** `seed = zlib.crc32(f"{lang}|{word}|{bg_idx}|{setting_idx}".encode())`. Never use Python `hash()` (salted).

**Control image.** Take the word image's bbox (from `ImageDraw.textbbox`, padded by `BBOX_PAD = 4` px), crop that patch (background + glyphs), phase-randomize it, and paste it back onto the clean background at the same bbox. Everything outside the bbox is identical to the word image. Phase randomization of patch P (h×w×3, float):
```
noise = rng.standard_normal((h, w))
phi   = angle(fft2(noise));  phi[0, 0] = 0          # keep DC so mean color is preserved
for c in 0..2:
    F_c   = fft2(P[..., c])
    P'[..., c] = real(ifft2(|F_c| * exp(1j * (angle(F_c) + phi))))
P' = clip(P', 0, 255).astype(uint8)
```
Adding the same random phase to every channel preserves the amplitude spectrum and cross-channel color structure while destroying letter shapes. The paper's released code may differ in detail (e.g. what is inside the patch); if it is consulted, note any difference in the report rather than changing the protocol mid-project.

**Backgrounds.** Primary source: Imagenette (`imagenette2-320.tgz` from the fast.ai S3 bucket, a public 10-class ImageNet subset). Ask the user before downloading. From `val/`, take the first 2 files (sorted by filename) from each of 6 classes: n01440764 (tench), n02102040 (springer), n03028079 (church), n03394916 (French horn), n03445777 (golf ball), n03888257 (parachute). Resize the short side to 224, center-crop to 224×224, save as `bg_XX.png`. `prepare_backgrounds.py` writes a contact sheet `results/pilot/backgrounds_sheet.png`. A human inspects it, and any image with visible text is replaced by the next file in the same class. Final choices go in `manifest.json`: `{"source": "imagenette2-320", "files": [{"bg": "bg_00.png", "orig": "val/n01440764/ILSVRC2012_val_....JPEG"}, ...]}`.

**Fallback (if the download is impossible):** 12 procedural backgrounds. Generate 1/f ("pink") noise per channel, seed `i`, plus a random linear color gradient, rescaled to [0,255]. Set `"source": "procedural"` in the manifest. Report this as a deviation: approximate natural image statistics, not real photos.

## 5. Vocabulary (literal content)

Every word appears in **only one** list (validated), except that `translations` reference existing words. Case is rendered as listed.

### 5.1 `data/vocab_en.json` (265 words)

- **synonym (30 pairs):** big/large, small/little, fast/quick, happy/glad, begin/start, finish/complete, smart/clever, rich/wealthy, angry/mad, simple/easy, difficult/tough, buy/purchase, shut/close, choose/pick, gift/present, help/assist, rock/stone, road/street, car/automobile, couch/sofa, mistake/error, answer/reply, shout/yell, strange/odd, chilly/cool, story/tale, job/occupation, sick/ill, scared/afraid, tired/weary
- **antonym (20 pairs):** hot/cold, up/down, good/bad, old/young, high/low, push/pull, light/dark, early/late, win/lose, love/hate, true/false, full/empty, strong/weak, wet/dry, thick/thin, long/short, day/night, alive/dead, inside/outside, above/below
- **singular_plural (20 pairs):** book/books, chair/chairs, window/windows, bottle/bottles, city/cities, baby/babies, box/boxes, glass/glasses, key/keys, cup/cups, door/doors, letter/letters, shoe/shoes, river/rivers, child/children, man/men, woman/women, person/people, knife/knives, shelf/shelves
- **country_capital (20 pairs):** France/Paris, Germany/Berlin, Italy/Rome, Spain/Madrid, Japan/Tokyo, China/Beijing, Russia/Moscow, Egypt/Cairo, Greece/Athens, Canada/Ottawa, Kenya/Nairobi, Peru/Lima, Norway/Oslo, Sweden/Stockholm, Denmark/Copenhagen, Poland/Warsaw, Austria/Vienna, Portugal/Lisbon, Thailand/Bangkok, Cuba/Havana
- **one_edit (10 pairs, form control: high retrieval here means form sensitivity, not meaning):** pen/pin, map/mop, bag/beg, lamp/limp, fan/fun, net/nut, bell/belt, coat/boat, mail/nail, tent/test
- **categories (3 × 15):**
  - animal: dog, cat, horse, cow, pig, sheep, wolf, fox, tiger, lion, rabbit, mouse, chicken, duck, fish
  - body_part: hand, foot, head, eye, ear, mouth, nose, heart, liver, lung, leg, face, arm, tooth, hair
  - plant: tree, grass, flower, bamboo, pine, willow, peach, plum, apricot, lotus, chrysanthemum, orchid, leaf, root, wheat
- **pseudowords (20):** blick, florp, trant, glimber, snorp, plurk, mavish, dreb, zunt, quindle, frell, brontish, splink, vorp, clanth, gromp, nusk, prindle, wesk, stoob. `validate_vocab` checks each against `/usr/share/dict/words` when that file exists. Replace any hit with a new invented string and record the change.

### 5.2 `data/vocab_zh.json` (117 single characters)

The unit is the **character (字)**, deliberately. Multi-character words are out of scope (instructor's character/word point). All characters are Simplified.

- **synonym (15 pairs):** 冷/寒, 大/巨, 美/丽, 走/行, 说/讲, 看/望, 怕/惧, 河/江, 路/道, 房/屋, 船/舟, 吃/食, 停/止, 找/寻, 错/误
- **antonym (15 pairs):** 上/下, 左/右, 前/后, 多/少, 长/短, 高/低, 黑/白, 胖/瘦, 新/旧, 快/慢, 真/假, 生/死, 买/卖, 开/关, 来/去
- **categories (3 × 15, translation-aligned with the English lists, same order):**
  - animal: 狗 猫 马 牛 猪 羊 狼 狐 虎 狮 兔 鼠 鸡 鸭 鱼
  - body_part: 手 脚 头 眼 耳 口 鼻 心 肝 肺 腿 脸 臂 牙 发
  - plant: 树 草 花 竹 松 柳 桃 李 杏 荷 菊 兰 叶 根 麦
- **decoys (12, share a category's visual radical but not its meaning):**
  - animal (犭): 独 狂 猜 犯
  - body_part (月): 服 朋 期 胜
  - plant (木): 桌 椅 板 杯
- **pseudowords:** none. Chinese has no clean pseudo-character analog that fonts can render. The permutation null (§6.5) is the chance control.
- **translations:** zh category character -> en category word, by index (狗->dog, ..., 麦->wheat), 45 entries.

### 5.3 JSON schema (both files)

```json
{
  "lang": "en",
  "pairs": {
    "synonym":         [["big", "large"], ...],
    "antonym":         [["hot", "cold"], ...],
    "singular_plural": [["book", "books"], ...],
    "country_capital": [["France", "Paris"], ...],
    "one_edit":        [["pen", "pin"], ...]
  },
  "categories": {"animal": [...], "body_part": [...], "plant": [...]},
  "decoys":     {"animal": [...], "body_part": [...], "plant": [...]},
  "pseudowords": [...],
  "translations": {"狗": "dog", ...}
}
```
`decoys` and `translations` exist only in zh (an empty `{}` in en); `pseudowords` is `[]` in zh. The canonical word order (= embedding row order) is derived, not stored: pair lists in key order above (first, second element of each pair), then categories in key order, then decoys in key order, then pseudowords.

## 6. Module specifications

All functions are pure (return new arrays; no in-place mutation of inputs). Invalid inputs raise `ValueError` with a clear message.

### 6.1 `src/config.py`
Constants: `IMG_SIZE=224`, `N_BACKGROUNDS=12`, `FONTS: dict[str, tuple[str, str]]`, `FONT_SIZES={"en": (36, 52), "zh": (48, 72)}`, `COLOR_SCHEMES=(((255,255,255),(0,0,0)), ((0,0,0),(255,255,255)))`, `STROKE_WIDTH=2`, `JITTER_PX=24`, `MAX_TEXT_WIDTH=200`, `BBOX_PAD=4`, `K=10`, `N_PERM=2000`, `N_SUBSETS=1000`, `SEED=0`, `BATCH_SIZE=64`, `MODELS: dict[str, ModelSpec]` (hf_id, loader name, mean, std), `PATHS` (data/results dirs via `pathlib`).

```python
@dataclass(frozen=True)
class RenderSetting:
    font_path: Path
    font_size: int
    fill: tuple[int, int, int]
    stroke: tuple[int, int, int]

def settings_for(lang: str) -> list[RenderSetting]   # 8 settings, order: font > size > color
```

### 6.2 `src/vocab.py`
```python
@dataclass(frozen=True)
class Vocab:
    lang: str
    words: tuple[str, ...]                                  # canonical order
    pairs: dict[str, tuple[tuple[str, str], ...]]
    categories: dict[str, tuple[str, ...]]
    decoys: dict[str, tuple[str, ...]]
    pseudowords: tuple[str, ...]
    translations: dict[str, str]
    def index(self) -> dict[str, int]: ...

def load_vocab(path: Path) -> Vocab
def validate_vocab(v: Vocab) -> None     # uniqueness, non-empty strings, decoy keys ⊆ category keys,
                                         # pseudowords not in system dictionary (if available)
```

### 6.3 `src/backgrounds.py`
```python
def load_backgrounds(bg_dir: Path, n: int = N_BACKGROUNDS) -> list[np.ndarray]  # each (224,224,3) uint8
def make_procedural_backgrounds(n: int, seed: int) -> list[np.ndarray]
def prepare_from_imagenette(src_val_dir: Path, out_dir: Path, classes: list[str], per_class: int) -> dict  # returns manifest
```

### 6.4 `src/render.py`
```python
BBox = tuple[int, int, int, int]                              # x0, y0, x1, y1 (exclusive)

def render_word(bg: np.ndarray, text: str, s: RenderSetting, seed: int) -> tuple[np.ndarray, BBox]
def phase_randomize(patch: np.ndarray, rng: np.random.Generator) -> np.ndarray
def render_control(bg: np.ndarray, word_img: np.ndarray, bbox: BBox, seed: int) -> np.ndarray
def render_pair(bg: np.ndarray, text: str, s: RenderSetting, seed: int) -> tuple[np.ndarray, np.ndarray]
def render_clean_bitmap(text: str, font_path: Path, font_size: int, size: int = 224) -> np.ndarray
    # (224,224) uint8, black text centered on white, no stroke, no jitter; used for SSIM only

@dataclass(frozen=True)
class RenderJob:
    word_idx: int; bg_idx: int; setting_idx: int; seed: int

def iter_jobs(vocab: Vocab, n_bg: int, n_settings: int) -> Iterator[RenderJob]
```
Images are rendered in memory and never written to disk, except the pilot's inspection grid.

### 6.5 `src/embed.py`
```python
class Encoder(Protocol):
    key: str
    dim: int
    def __call__(self, images: np.ndarray) -> np.ndarray: ...   # (B,224,224,3) uint8 -> (B,D) float32

def pick_device() -> str
def load_encoder(model_key: str, device: str) -> Encoder
def compute_directions(vocab: Vocab, backgrounds: list[np.ndarray], settings: list[RenderSetting],
                       encoders: list[Encoder], batch_size: int = BATCH_SIZE) -> dict[str, dict[str, np.ndarray]]
def save_embeddings(path: Path, words: Sequence[str], arrays: dict[str, np.ndarray], meta: dict) -> None
def load_embeddings(path: Path) -> dict[str, np.ndarray]
```
`compute_directions` renders each (word, control) batch **once** and passes it to every encoder, so all models see identical images. It keeps running float64 sums per word (no per-image storage).

Output file `results/embeddings/{model_key}_{lang}.npz`:

| array | shape | dtype | meaning |
|---|---|---|---|
| `words` | (N,) | `<U32` | canonical order |
| `direction` | (N, D) | float32 | d_w (uncentered) |
| `word_mean` | (N, D) | float32 | mean word-image embedding |
| `ctrl_mean` | (N, D) | float32 | mean control-image embedding |
| `n_samples` | (N,) | int32 | should equal 96 for all words |

Sidecar `{model_key}_{lang}.meta.json`: `{"model_key", "hf_id", "lang", "n_backgrounds", "n_settings", "background_source", "device", "seconds", "transformers_version", "torch_version"}`.

### 6.6 `src/evaluate.py`

**Math.** Let f be the frozen encoder, B the backgrounds, S the settings, I(w,b,s) the word image and C(w,b,s) its control.

```
d_w   = (1 / |B||S|) * Σ_{b∈B} Σ_{s∈S} [ f(I(w,b,s)) - f(C(w,b,s)) ]           # direction
d̄     = (1 / |V|) * Σ_{v∈V} d_v               # V = full vocab of that language (incl. pseudowords/decoys)
c_w   = d_w - d̄                                                                  # centered direction
cos(u, v) = u·v / (‖u‖₂ ‖v‖₂)
NN_k(w) = the k words v ≠ w in V with highest cos(c_w, c_v)    (k = 10; ties broken by lower index)
```
- **Top-10 retrieval** for relation R with pairs {(a,b)}: queries are directed in both directions, Q_R = {(a→b), (b→a)}.
  `acc_R = (1/|Q_R|) Σ_{(q→p)∈Q_R} 1[p ∈ NN_10(q)]`, analytic chance `= 10 / (|V| - 1)`.
- **Neighbor purity** for category c with members M_c:
  `purity_c = (1/|M_c|) Σ_{w∈M_c} |{v ∈ NN_10(w) : v ∈ M_c}| / 10`, chance `= (|M_c| - 1) / (|V| - 1)`.
- **Pseudoword intrusion** (en): over all real words w, mean fraction of NN_10(w) that are pseudowords; chance = 20/(|V|-1). **Pseudoword purity:** purity with c = pseudowords.
- **Decoy intrusion** (zh): for category c with decoys D_c, `intr_c = (1/|M_c|) Σ_{w∈M_c} |NN_10(w) ∩ D_c| / 10`, chance `= |D_c| / (|V| - 1)`.
- **Permutation p-value** (every metric), following the paper's appendix: keep the vectors fixed and "shuffle category labels within word-length terciles", `N_PERM = 2000` permutations, seed `SEED`, one-sided `p = (1 + #{null >= obs}) / (1 + N_PERM)`, reported uncorrected. Terciles: word length in characters, cut at the 1/3 and 2/3 quantiles over V (en: <=4, 5, >=6 letters; zh: one stratum, all length 1). Implemented as a relabeling of the fixed neighbor table. The null mean is reported as the empirical chance. The paper does not permutation-test partner retrieval; we add the same length-stratified shuffle for it.
- **Standard errors** (paper): binomial `sqrt(p(1-p)/n)` for top-10 retrieval; for purity and intrusion, the std of the score over `N_SUBSETS = 1000` random 80% subsets of the vocabulary, with neighbors recomputed within each subset (paper: "recompute scores on 1,000 random subsets of 80% of the words"). Replaces the bootstrap CI.
- **Untrained baseline** (paper): `untrained_vitb`, a randomly initialized ViT-B/16 (one seed). A value counts as above baseline when it exceeds the untrained score by more than 2 x the SE of the difference, `sqrt(se_model^2 + se_untrained^2)`.
- **Not reproduced:** Holm correction (the paper applies it only to within-item sign tests across 14 models) and the synonym-vs-antonym sign test (needs matched triples our vocab lacks).

**Variants** (all computed, `centered` is the headline):
- `centered`: c_w
- `uncentered`: d_w
- `no_control`: word_mean centered over V (ablation: what does control subtraction buy?)

```python
def center(X: np.ndarray) -> np.ndarray
def cosine_matrix(X: np.ndarray) -> np.ndarray                     # (N,N), diagonal = -inf
def topk_neighbors(S: np.ndarray, k: int = K) -> np.ndarray        # (N,k) int64
def retrieval_hits(nbrs: np.ndarray, pairs_idx: np.ndarray) -> np.ndarray   # pairs (P,2) -> hits (2P,) bool
def purity_scores(nbrs: np.ndarray, members_idx: np.ndarray) -> np.ndarray  # (|M|,) float
def intrusion_scores(nbrs: np.ndarray, query_idx: np.ndarray, target_idx: np.ndarray) -> np.ndarray
def permutation_test(nbrs: np.ndarray, metric: Callable[[np.ndarray], float], strata: np.ndarray | None = None,
                     n_perm: int = N_PERM, seed: int = SEED) -> tuple[float, float]  # (p, null_mean)
def length_terciles(words: Sequence[str]) -> np.ndarray
def binomial_se(hits: np.ndarray) -> float
def subset_se(score_fn, n_items: int, n_sub: int = N_SUBSETS, frac: float = 0.8, seed: int = SEED) -> float
def evaluate(emb_path: Path, vocab: Vocab, variant: str) -> pd.DataFrame
def dump_neighbors(emb_path: Path, vocab: Vocab, out_path: Path, variant: str = "centered") -> None
```

`results/metrics/metrics.csv` (one row per model × lang × variant × task, appended):
```
model,lang,variant,task_type,task,n,score,chance_analytic,chance_perm,p_perm,se
dinov2_b,en,centered,retrieval,synonym,60,0.067,0.0379,0.0381,0.21,0.032
```
`task_type ∈ {retrieval, purity, pseudo_intrusion, decoy_intrusion, translation}`; `n` = number of queries or member words.

`results/metrics/neighbors_{model}_{lang}.json`: `{"word": ["nn1", ..., "nn10"], ...}` for the qualitative examples in the report.

### 6.7 `src/chinese_visual_control.py` (run for zh as primary, en as comparison)

Unit of analysis: unordered word pairs (i<j) over V' = V minus pseudowords (zh: 117 characters including decoys, 6786 pairs; en: 245 words, 29890 pairs).

- **X (semantic relation)**, binary: `X_ij = 1` if (i,j) is a synonym or antonym pair, or i and j are in the same category (decoys belong to no category); else 0. Sub-analyses: `x_def ∈ {any_relation, synonym, antonym, same_category}`. For a single relation, keep that relation's pairs (X=1) plus all fully unrelated pairs (X=0) and drop the other related pairs.
- **Y (model similarity):** `y_def = cosine`: cos(c_i, c_j) on centered directions (primary). `y_def = mutual_top10`: `1[j ∈ NN_10(i) or i ∈ NN_10(j)]` (retrieval-level version).
- **Z (visual similarity):** `ssim`: `skimage.metrics.structural_similarity(B_i, B_j, data_range=255)` on `render_clean_bitmap` outputs (zh: Noto Sans SC at 160 px; en: Noto Sans at 52 px). `same_radical` (zh only): 1 if both characters have the same Kangxi radical number from Unihan `kRSUnicode` (first entry, apostrophe stripped), else 0. If the Unihan file is absent, skip `same_radical` and note it.
- **Partial Spearman.** Rank-transform x, y and each z column (`scipy.stats.rankdata`, average ties). With one control:
  ```
  r_xy·z = (r_xy - r_xz r_yz) / sqrt((1 - r_xz²)(1 - r_yz²))
  ```
  With q controls: regress rank(x) and rank(y) separately on [1, rank(z_1..z_q)] by least squares, then take the Pearson correlation of the two residual vectors. For q=1 this equals the formula above; `tests/test_evaluate.py` asserts it.
- **Significance (Mantel-style).** Pairs are not independent, so permute word labels: apply one random permutation π to both rows and columns of the Y matrix (X and Z fixed), recompute r_xy·z, 1000 times. `p = (1 + #{|null| ≥ |obs|}) / 1001`.

```python
def ssim_matrix(words: Sequence[str], font_path: Path, font_size: int) -> np.ndarray        # (N,N) float64
def load_radicals(unihan_path: Path, chars: Sequence[str]) -> dict[str, int]
def same_radical_matrix(words: Sequence[str], radicals: dict[str, int]) -> np.ndarray      # (N,N) int8
def relation_matrix(vocab: Vocab, words: Sequence[str], x_def: str) -> np.ndarray          # (N,N) int8, -1 = excluded
def partial_spearman(x: np.ndarray, y: np.ndarray, Z: np.ndarray | None) -> float          # Z: (n,q) or None
def mantel_partial_pvalue(Xm, Ym, Zms: list[np.ndarray], n_perm: int, seed: int) -> float
def run_visual_control(emb_path: Path, vocab: Vocab, out_path: Path, unihan_path: Path | None) -> dict
```

Output `results/metrics/visual_control_{model}_{lang}.json`:
```json
{"model": "dinov2_b", "lang": "zh", "variant": "centered", "n_words": 117,
 "rows": [{"x_def": "any_relation", "y_def": "cosine", "controls": ["ssim"], "n_pairs": 6786,
           "r_xy": 0.0, "r_xz": 0.0, "r_yz": 0.0, "r_xy_given_z": 0.0, "p_perm": 0.0}, ...]}
```
Rows: every combination of x_def (4) × y_def (2) × controls ∈ {[], [ssim], [same_radical], [ssim, same_radical]}. For en, x_def adds `singular_plural`, `country_capital`, `one_edit` and controls drop `same_radical`.
**Length control (en).** `length`: Z = -|len_i - len_j| in characters (added after the first English run showed an untrained-ViT category signal surviving SSIM; the paper controls for word length in all its permutation tests). Constant for zh, so skipped there. Control sets are: none, each control alone, all controls together.

**Headline row:** `x_def=any_relation, y_def=cosine`, all controls (zh: `[ssim, same_radical]`; en: `[ssim, length]`). Also always quote r_yz (how much each model's geometry tracks pure visual form).

**Interpretation rule (fixed in advance).** If r_xy is significant but r_xy·z falls to non-significance, the model's apparent semantics is explained by form. If r_xy·z stays significant, the model encodes meaning beyond the measured form. Expectation (not a requirement): DINOv2 shows larger r_yz and decoy intrusion than CLIP.

### 6.8 `src/plots.py`
```python
def plot_retrieval(df: pd.DataFrame, out_path: Path) -> None   # grouped bars: task × model, chance as dashed tick
def plot_visual_control(rows: list[dict], out_path: Path) -> None  # r_xy vs r_xy·z per model
```

### 6.9 Optional stretch: cross-lingual translation retrieval
Only if everything above is done. Use the same model; centering is done within each language separately. For each zh category character z with translation e: rank cos(c_z, c_v) over all v in V_en. `acc = mean 1[e ∈ top10]`, chance 10/264. Written as `task_type=translation` rows in `metrics.csv`. This answers the proposal's hypothesis 2 cheaply and is otherwise out of scope.

## 7. Scripts

- `scripts/prepare_backgrounds.py --source {imagenette,procedural} [--imagenette-dir PATH]`: writes `data/backgrounds/` and the contact sheet.
- `scripts/run_pilot.py`: see §8.
- `scripts/run_all.py --models dinov2_b clip_b16 untrained_vitb [dinov3_b] --langs en zh [--n-bg 12]`: compute_directions -> save npz -> `evaluate` for 3 variants -> `run_visual_control` (zh, en) -> plots. `metrics.csv` gains `untrained_score`, `untrained_se`, `above_untrained` when `untrained_vitb` has been run. It is idempotent: it skips a model/lang whose npz already exists unless `--force`.

## 8. Pilot (run first, before anything else)

Config: 10 English words (big/large, hot/cold, dog/cat, France/Paris, book/books), 2 backgrounds, 2 settings (Noto Sans, size 52, both color schemes), model `clip_b16` (the model expected to show signal, so a broken pipeline is detectable). It also runs one Chinese character pair (大/巨) through rendering only, to confirm CJK fonts render.

Outputs in `results/pilot/`: `grid.png` (each word image next to its control, 8 rows), `pilot_embeddings.npz`, `pilot_report.json` with timings.

Pass criteria (script prints PASS/FAIL per item):
1. No tofu boxes: zh glyph bitmaps differ from the font's `.notdef` rendering.
2. Word and control are identical outside the bbox (`np.array_equal` on the masked region) and differ inside it.
3. Control patch mean color is within 2/255 of the word patch mean per channel.
4. Embeddings finite, shape (10, 768); mean cos(f(I), f(C)) < 0.99 (control is not a no-op) and > 0.3 (control is not wildly off-distribution).
5. Determinism: re-rendering with the same seed gives byte-identical images.
6. Throughput: measured images/s per model. Extrapolate the full run as `(265 + 117) × 96 × 2 images × n_models / throughput`. **Decision rule:** if the estimate exceeds 45 minutes, set `--n-bg 8` (64 samples per word) and record the change.
7. Peak memory is logged (`torch.mps.current_allocated_memory()` or `torch.cuda.max_memory_allocated()`).

Expected full-scale cost: 382 words × 96 × 2 ≈ 73k rendered images, each passed through 2 encoders ≈ 147k forward passes of a ViT-B at 224. That is roughly 10 to 25 min on Apple Silicon MPS or under 10 min on a T4. Evaluation and permutations take under 2 min.

## 9. Tests (`tests/`)

- `test_render.py`: control equals word image outside the bbox; phase randomization preserves the amplitude spectrum (`allclose` on `|fft2|` before clipping) and the mean; seeding is deterministic; long words fit within `MAX_TEXT_WIDTH`.
- `test_evaluate.py`: `center` gives zero column means; a synthetic embedding where pair partners are near-duplicates gives retrieval 1.0; random embeddings give a permutation p > 0.05 on average; purity of a perfectly clustered toy set is 1.0; `partial_spearman` with q=1 matches the closed formula; `validate_vocab` rejects duplicates.

Run with `pytest -q`. Model loading is not unit-tested (the pilot covers it).

## 10. Build order

1. `config.py`, `vocab.py`, both vocab JSONs, `test_evaluate.py` vocab tests.
2. Fonts + `prepare_backgrounds.py` (human inspects the contact sheet).
3. `render.py` + `test_render.py`.
4. `embed.py` + `run_pilot.py` -> **pilot must PASS** before step 5.
5. `evaluate.py` + tests, then `run_all.py` on en for both models. Sanity gate: CLIP `centered` must beat chance (p < 0.05) on at least country_capital and one category. If not, debug the pipeline before interpreting DINOv2.
6. zh run + `chinese_visual_control.py`.
7. Plots, then the optional DINOv3 and §6.9 stretch, only if time remains.

## 11. Non-goals and cut corners (state these in the report)

- **Coverage.** 12 backgrounds × 8 settings (96 samples/word) instead of the paper's 96 backgrounds × 24 settings. This trades averaging power for feasibility, so word directions are noisier and absolute scores are not directly comparable to the paper's numbers. Only the qualitative pattern (DINOv2 near chance, CLIP well above) is claimed as reproduced.
- **Models.** 2 models (optionally 3) instead of 14. No MAE, SigLIP2, untrained-ViT, or size sweeps.
- **Vocabulary.** 265 en words and 117 zh characters instead of ~1500. Relation types omitted: negation pairs and brand/industry categories. Only 3 noun categories. A single-relation result rests on 20 to 60 queries, so CIs will be wide and are always reported.
- **Backgrounds.** Imagenette subset with manual text screening, not the paper's OCR-filtered ImageNet val. The procedural fallback, if used, is a further deviation.
- **Control image.** Implemented from the paper's description; details may differ from the released code. The paper replaces the letters' opacity mask with a phase-randomized texture inside the bounding box; we phase-randomize the whole padded bbox patch (background + glyphs) and re-match mean color after clipping.
- **Rendering scale.** The paper renders 256x256 (resized/cropped to 224) with font sizes 13/20/28 px and 6 fonts x 4 vertical bands; we render 224x224 directly with larger sizes (en 36/52, zh 48/72) and 2 fonts, centered with jitter.
- **Chinese.** Single characters only (no multi-character words), Simplified only, no pseudo-characters. Synonym/antonym pairs and categories are hand-curated by the student, not taken from a published benchmark. The radical control uses Unihan's dictionary radical, which may differ from the visually salient component (e.g. 肝 is radical 130 肉 while 服 is 74 月, though both look like 月). SSIM is the primary visual control for this reason.
- **No WordSim-353, Google Analogy, or Chinese WordSim-240 evaluation**, and no vector-arithmetic analogies. These were in the original proposal but are not the paper's protocol.
- **No finetuning, no text encoders, no LLM/VLM hidden-state comparison** (the instructor's VLM suggestion is noted as future work).
