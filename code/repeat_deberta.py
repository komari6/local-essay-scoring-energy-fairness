"""Repeat the DeBERTa inference-energy measurement on the 100-essay sample with the saved fine-tuned model.
Usage: python repeat_deberta.py --model results/deberta-20261125-141412/model --out results/repeatN-deberta"""
import argparse, json
from pathlib import Path
import pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import train_deberta as T

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--pilot", default="data/pilot_sample_100.csv"); ap.add_argument("--full", required=True)
a = ap.parse_args()
full = pd.read_csv(a.full, usecols=lambda c: not c.startswith("source_text")).dropna(subset=["full_text", "score"])
p = pd.read_csv(a.pilot)
pilot = full[full["essay_id"].isin(set(p["essay_id"]))].set_index("essay_id").loc[p["essay_id"]].reset_index()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSequenceClassification.from_pretrained(a.model, dtype=torch.float32)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
summary = []
for d in ["cuda", "cpu"]:
    for bs in [1, 16]:
        entry, res = T.inference_run(model, tok, pilot, d, bs, 30, 512)
        entry["device"] = "gpu" if d == "cuda" else "cpu"
        res.to_csv(out / f"deberta-finetuned_bs{bs}__{entry['device']}.csv", index=False)
        summary.append(entry)
(out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
print("saved", out)
