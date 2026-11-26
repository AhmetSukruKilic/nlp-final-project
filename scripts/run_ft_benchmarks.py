"""Q13: one outside benchmark (ADR-QL18) for one model, rows appended to `ft_benchmarks.csv`.

Thin wrapper around VLMEvalKit's own inference and scoring (never a re-implemented scorer). Runs in the
VLMEvalKit venv (`~/q13_work/venv`, layered on this repo's `.venv` for torch and transformers):

    ~/q13_work/venv/bin/python -m scripts.run_ft_benchmarks --benchmark MMStar                  # base model
    ~/q13_work/venv/bin/python -m scripts.run_ft_benchmarks --benchmark MTVQA_TEST \
        --adapter results/<user>/adapters/lm_seed0/adapter --tag lm_seed0

An adapter is merged in memory into VLMEvalKit's loaded model with `src.vlm.merge_adapter` (the Q10
merge), instead of saving a 7.5 GB merged checkpoint per adapter (ADR-QL21). VLMEvalKit's Qwen2.5-VL-3B
entry is used unchanged (pixel limits, prompts, greedy settings), except attention: `flash_attention_2`
becomes `sdpa` because flash-attn is not installed on DTU HPC. Same for base and adapters.

Rows: `benchmark, lang, model, seed, metric, score, n`. Re-running a (benchmark, model, seed) replaces its
rows. Inference resumes from VLMEvalKit's partial pickle if a job was cut off.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

BENCHMARKS = ("MTVQA_TEST", "MMStar")
VLMEVAL_KEY = "Qwen2.5-VL-3B-Instruct"
COLUMNS = ["benchmark", "lang", "model", "seed", "metric", "score", "n"]
# MTVQA categories are upper-case language codes; ours are ISO 639-1 lower-case (KR is Korean).
MTVQA_LANG = {"AR": "ar", "DE": "de", "FR": "fr", "IT": "it", "JA": "ja", "KR": "ko", "RU": "ru",
              "TH": "th", "VI": "vi", "Average": "all"}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    p.add_argument("--adapter", type=Path, help="Q09 adapter folder (with adapter_config.json)")
    p.add_argument("--tag", help="model label, e.g. lm_seed0; required with --adapter")
    p.add_argument("--work-dir", type=Path, default=Path.home() / "q13_work" / "runs")
    p.add_argument("--limit", type=int, help="first N questions only (smoke; rows are not written)")
    a = p.parse_args(argv)
    if (a.adapter is None) != (a.tag is None):
        p.error("--adapter and --tag go together (base model: neither)")
    if a.tag is not None:
        model_seed(a.tag)  # validates
    return a


def model_seed(tag: str | None) -> tuple[str, float]:
    """`lm_seed1` -> ("lm", 1); no tag -> ("base", nan)."""
    if tag is None:
        return "base", float("nan")
    m = re.fullmatch(r"(lm|vision)_seed(\d+)", tag)
    if not m:
        raise SystemExit(f"--tag {tag!r}: expected lm_seed<N> or vision_seed<N>")
    return m.group(1), float(m.group(2))


def rows_mtvqa(scores: dict, counts: dict, model: str, seed: float) -> list[dict]:
    """VLMEvalKit's MTVQA result {category: accuracy x 100} -> one row per language and 'all'."""
    return [dict(benchmark="MTVQA_TEST", lang=MTVQA_LANG.get(k, k.lower()), model=model, seed=seed,
                 metric="substring_acc", score=float(v), n=int(counts[k])) for k, v in scores.items()]


def rows_mmstar(acc: pd.DataFrame, n: int, model: str, seed: float) -> list[dict]:
    """VLMEvalKit's MMStar acc table (one row, 'Overall' + category columns, fractions) -> en rows x 100."""
    r = acc.iloc[0]
    out = [dict(benchmark="MMStar", lang="en", model=model, seed=seed, metric="acc",
                score=float(r["Overall"]) * 100, n=n)]
    for c in acc.columns:
        if c not in ("split", "Overall"):
            out.append(dict(benchmark="MMStar", lang=f"en:{c}", model=model, seed=seed, metric="acc",
                            score=float(r[c]) * 100, n=n // 6))
    return out


def upsert(path: Path, rows: list[dict]) -> pd.DataFrame:
    """Replace rows with the same (benchmark, model, seed), then append; seed NaN = base."""
    new = pd.DataFrame(rows, columns=COLUMNS)
    if path.exists():
        old = pd.read_csv(path)
        key = set(zip(new.benchmark, new.model, new.seed.fillna(-1)))
        keep = [k not in key for k in zip(old.benchmark, old.model, old.seed.fillna(-1))]
        new = pd.concat([old[keep], new], ignore_index=True)
    new = new.sort_values(["benchmark", "model", "seed", "lang"], na_position="first", ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False, float_format="%.4f")
    return new


def _sdpa_instead_of_flash_attention() -> None:
    from transformers import PreTrainedModel

    orig = PreTrainedModel.from_pretrained.__func__

    def from_pretrained(cls, *args, **kwargs):
        if kwargs.get("attn_implementation") == "flash_attention_2":
            kwargs["attn_implementation"] = "sdpa"
        return orig(cls, *args, **kwargs)

    PreTrainedModel.from_pretrained = classmethod(from_pretrained)


def run(a: argparse.Namespace) -> None:
    from vlmeval.config import supported_VLM
    from vlmeval.dataset import build_dataset
    from vlmeval.inference import infer_data_job
    from vlmeval.smp import get_pred_file_path

    from src.config import CORE_DIR
    from src.vlm import merge_adapter

    _sdpa_instead_of_flash_attention()
    model, seed = model_seed(a.tag)
    name = VLMEVAL_KEY if a.tag is None else f"{VLMEVAL_KEY}-{a.tag}"
    work = a.work_dir / name
    work.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset(a.benchmark)
    if a.limit:
        dataset.data = dataset.data.iloc[: a.limit].reset_index(drop=True)
    vlm = supported_VLM[VLMEVAL_KEY]()
    if a.adapter is not None:
        vlm.model = merge_adapter(vlm.model, a.adapter.resolve())
        print(f"merged adapter {a.adapter} ({a.tag})", flush=True)
    infer_data_job(vlm, work_dir=str(work), model_name=name, dataset=dataset, verbose=False)
    result_file = get_pred_file_path(str(work), name, a.benchmark, use_env_format=True)
    scores = dataset.evaluate(result_file, model="exact_matching")
    print(scores)
    if a.limit:
        print(f"--limit {a.limit}: smoke only, ft_benchmarks.csv not written")
        return
    if a.benchmark == "MTVQA_TEST":
        counts = dataset.data.category.value_counts().to_dict() | {"Average": len(dataset.data)}
        rows = rows_mtvqa(scores, counts, model, seed)
    else:
        rows = rows_mmstar(pd.DataFrame(scores), len(dataset.data), model, seed)
    d = upsert(CORE_DIR / "ft_benchmarks.csv", rows)
    print(d[(d.benchmark == a.benchmark) & (d.model == model)].to_string(index=False))


if __name__ == "__main__":
    sys.exit(run(parse_args()))
