"""Base-model reference for Q09's dev metric: Qwen2.5-VL-3B without an adapter, same eval_dev, bf16."""
import csv, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `src`
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from src.ft_train import eval_dev, read_jsonl
from src.vlm import VLM_ID

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
data = Path("data/finetune")
processor = AutoProcessor.from_pretrained(VLM_ID)
model = AutoModelForImageTextToText.from_pretrained(VLM_ID, dtype=torch.bfloat16).to("cuda").eval()
split_rows = list(csv.DictReader(open(data / "split.tsv", encoding="utf-8"), delimiter="\t"))
dev = [e for e in read_jsonl(data / "examples_dev.jsonl") if e["kind"] == "word"]
m = eval_dev(model, processor, dev, split_rows, "cuda")
(out / "dev_metric.json").write_text(json.dumps(m, indent=1) + "\n")
print("base dev", json.dumps(m))
