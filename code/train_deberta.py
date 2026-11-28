"""Fine-tuned encoder arm: train DeBERTa-v3 on ASAP 2.0, measure training energy,
then score the same 100 pilot essays on GPU and CPU with measured inference energy.

Split (fixed, seed 42):
  - the 100 pilot essays are held out entirely (direct comparison with the LLM arm)
  - a further stratified test set (--test-n, default 2000) is held out for a stable QWK
  - validation set (--val-n, default 1000) for model selection
  - the remainder (optionally capped by --train-n) is the training set

Usage:
  python train_deberta.py --full data/../../Data/ASAP2_train_sourcetexts.csv \
      --pilot data/pilot_sample_100.csv --model microsoft/deberta-v3-base --epochs 2

Outputs go to results/deberta-<timestamp>/ : summary.json, per-essay CSVs in the same
format as grade_pilot.py (so analyze_pilot.py works on them), and the trained model.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from codecarbon import OfflineEmissionsTracker
from sklearn.metrics import cohen_kappa_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

OUT = Path(__file__).parent / "results"
KEEP = ["essay_id", "prompt_name", "gender", "race_ethnicity", "ell_status",
        "economically_disadvantaged", "student_disability_status"]


def tracker(name: str) -> OfflineEmissionsTracker:
    return OfflineEmissionsTracker(project_name=name, country_iso_code=__import__("os").environ.get("CODECARBON_COUNTRY", "USA"),
                                   measure_power_secs=1, save_to_file=False, log_level="error")


def energy(t: OfflineEmissionsTracker, seconds: float) -> dict:
    d = t.final_emissions_data
    return {"seconds": seconds, "cpu_kwh": d.cpu_energy, "gpu_kwh": d.gpu_energy,
            "ram_kwh": d.ram_energy, "total_kwh": d.energy_consumed, "co2_kg": d.emissions}


def measure_idle(seconds: int) -> dict:
    t = tracker("idle"); t.start(); time.sleep(seconds); t.stop()
    return energy(t, seconds)


def net_wh(run: dict, idle: dict) -> float:
    return (run["total_kwh"] - idle["total_kwh"] * run["seconds"] / idle["seconds"]) * 1000


class Essays(Dataset):
    def __init__(self, df: pd.DataFrame, tok, max_len: int):
        # The prompt name is given as the first segment so one model can serve all 7 prompts.
        self.enc = tok(list(df["prompt_name"].astype(str)), list(df["full_text"].astype(str)),
                       truncation="only_second", max_length=max_len)
        self.y = df["score"].astype(float).to_numpy()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.enc.items()} | {"labels": self.y[i]}


def collate(tok):
    def f(batch):
        labels = torch.tensor([b.pop("labels") for b in batch], dtype=torch.float)
        out = tok.pad(batch, return_tensors="pt")
        out["labels"] = labels
        return out
    return f


def to_score(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 1, 6).astype(int)


@torch.no_grad()
def predict(model, loader, device) -> np.ndarray:
    model.eval()
    preds = []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items() if k != "labels"}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            preds.append(model(**b).logits.squeeze(-1).float().cpu().numpy())
    return np.concatenate(preds)


def split(full: pd.DataFrame, pilot_ids: set, a) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rest = full[~full["essay_id"].isin(pilot_ids)]
    strat = rest["prompt_name"].astype(str) + "|" + rest["score"].astype(str)
    rng = np.random.RandomState(a.seed)
    order = rest.assign(_r=rng.rand(len(rest)), _s=strat).sort_values("_r")
    # proportional stratified draw by prompt x score
    def draw(df: pd.DataFrame, n: int) -> pd.DataFrame:
        # first round(frac * group size) rows of each (already shuffled) prompt x score cell
        rank = df.groupby("_s").cumcount()
        size = df.groupby("_s")["_s"].transform("size")
        return df[rank < (size * n / len(df)).round()]

    test = draw(order, a.test_n)
    rem = order.drop(test.index)
    val = draw(rem, a.val_n)
    train = rem.drop(val.index)
    if a.train_n:
        train = train.head(a.train_n)  # already shuffled
    return (train.drop(columns=["_r", "_s"]), val.drop(columns=["_r", "_s"]), test.drop(columns=["_r", "_s"]))


def score_rows(df: pd.DataFrame, pred: np.ndarray, latency: float) -> pd.DataFrame:
    return pd.DataFrame({"idx": range(len(df)), **{c: df[c].to_numpy() for c in KEEP if c in df},
                         "human": df["score"].astype(int).to_numpy(), "pred": to_score(pred),
                         "raw": np.round(pred, 4), "latency_s": latency})


def inference_run(model, tok, df, device_name: str, batch_size: int, idle_secs: int, max_len: int) -> tuple[dict, pd.DataFrame]:
    device = torch.device(device_name)
    model.to(device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, torch.get_num_threads()))
    loader = DataLoader(Essays(df, tok, max_len), batch_size=batch_size, collate_fn=collate(tok))
    predict(model, DataLoader(Essays(df.head(4), tok, max_len), batch_size=batch_size, collate_fn=collate(tok)), device)  # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()
    idle = measure_idle(idle_secs)
    t = tracker(f"infer_{device_name}_bs{batch_size}"); t.start(); t0 = time.time()
    pred = predict(model, loader, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    secs = time.time() - t0; t.stop()
    run = energy(t, secs)
    res = score_rows(df, pred, secs / len(df))
    net = net_wh(run, idle)
    entry = {"model": "deberta-finetuned", "device": device_name, "batch_size": batch_size, "n": len(df),
             "parsed": len(df), "qwk": cohen_kappa_score(res.human, res.pred, weights="quadratic"),
             "exact_agree": float((res.human == res.pred).mean()), "mean_latency_s": secs / len(df),
             "energy_total_wh": run["total_kwh"] * 1000, "energy_net_wh": net, "wh_per_essay_net": net / len(df),
             "cpu_wh": run["cpu_kwh"] * 1000, "gpu_wh": run["gpu_kwh"] * 1000, "co2_g": run["co2_kg"] * 1000,
             "idle": idle, "run": run}
    print(f"[infer {device_name} bs={batch_size}] QWK={entry['qwk']:.3f} s/essay={entry['mean_latency_s']:.3f} "
          f"net Wh/essay={entry['wh_per_essay_net']:.5f}")
    return entry, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True, help="full ASAP 2.0 CSV")
    ap.add_argument("--pilot", default="data/pilot_sample_100.csv")
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--train-n", type=int, default=0, help="cap on training essays (0 = all remaining)")
    ap.add_argument("--val-n", type=int, default=1000)
    ap.add_argument("--test-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--idle-secs", type=int, default=30)
    ap.add_argument("--min-free-vram", type=float, default=5.5, help="GB free required before training")
    ap.add_argument("--infer-devices", nargs="+", default=["cuda", "cpu"])
    ap.add_argument("--infer-batches", nargs="+", type=int, default=[1, 16])
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    full = pd.read_csv(a.full).drop(columns=[c for c in ["source_text_1", "source_text_2", "source_text_3", "source_text_4"]], errors="ignore")
    full = full.dropna(subset=["full_text", "score"])
    pilot = pd.read_csv(a.pilot)
    pilot = full[full["essay_id"].isin(set(pilot["essay_id"]))].set_index("essay_id").loc[pilot["essay_id"]].reset_index()
    train, val, test = split(full, set(pilot["essay_id"]), a)
    print(f"train={len(train)} val={len(val)} test={len(test)} pilot={len(pilot)}")

    run_dir = OUT / f"deberta-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, d in [("train", train), ("val", val), ("test", test)]:
        d[["essay_id"]].to_csv(run_dir / f"split_{name}_ids.csv", index=False)

    dev = torch.device("cuda")
    free_gb = torch.cuda.mem_get_info()[0] / 1e9
    print(f"[check] free VRAM before training: {free_gb:.2f} GB", flush=True)
    if free_gb < a.min_free_vram:
        raise SystemExit(f"Only {free_gb:.2f} GB VRAM free (need {a.min_free_vram}). Another process (e.g. a model "
                         "loaded in LM Studio) is using the GPU; training would spill into shared memory and "
                         "distort the energy measurement. Unload it (`lms unload --all`) and re-run.")
    tok =AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=1, problem_type="regression", dtype=torch.float32).to(dev)
    tl = DataLoader(Essays(train, tok, a.max_len), batch_size=a.batch, shuffle=True, collate_fn=collate(tok))
    # batch 4 everywhere on the 6 GB card: larger batches at 512 tokens spill into shared memory (5-15x slower)
    vl = DataLoader(Essays(val, tok, a.max_len), batch_size=a.batch, collate_fn=collate(tok))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = math.ceil(len(tl) / a.grad_accum) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    # ---- training energy (includes per-epoch validation, as a practitioner would run it) ----
    idle = measure_idle(a.idle_secs)
    t = tracker("train"); t.start(); t0 = time.time()
    best, history = -1.0, []
    for ep in range(a.epochs):
        model.train()
        for i, b in enumerate(tl):
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(**{k: v for k, v in b.items() if k != "labels"})
                loss = torch.nn.functional.mse_loss(out.logits.squeeze(-1).float(), b["labels"]) / a.grad_accum
            loss.backward()
            if (i + 1) % a.grad_accum == 0 or i + 1 == len(tl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(); sched.step()
            if i % 200 == 0:
                print(f"  epoch {ep + 1} step {i}/{len(tl)} loss={loss.item() * a.grad_accum:.3f} "
                      f"elapsed={time.time() - t0:.0f}s free_vram={torch.cuda.mem_get_info()[0] / 1e9:.2f}GB", flush=True)
        torch.cuda.empty_cache()
        vq = cohen_kappa_score(val["score"].astype(int), to_score(predict(model, vl, dev)), weights="quadratic")
        torch.cuda.empty_cache()
        history.append({"epoch": ep + 1, "val_qwk": vq, "elapsed_s": time.time() - t0})
        print(f"[epoch {ep + 1}] val QWK={vq:.3f}", flush=True)
        if vq > best:
            best = vq
            model.save_pretrained(run_dir / "model"); tok.save_pretrained(run_dir / "model")
    torch.cuda.synchronize()
    secs = time.time() - t0; t.stop()
    train_run = energy(t, secs)
    train_info = {"model": a.model, "train_n": len(train), "val_n": len(val), "epochs": a.epochs,
                  "max_len": a.max_len, "lr": a.lr, "effective_batch": a.batch * a.grad_accum,
                  "best_val_qwk": best, "history": history, "idle": idle, "run": train_run,
                  "energy_total_wh": train_run["total_kwh"] * 1000, "energy_net_wh": net_wh(train_run, idle),
                  "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9}
    print(f"[train] {secs / 60:.1f} min, total {train_info['energy_total_wh']:.1f} Wh, "
          f"net {train_info['energy_net_wh']:.1f} Wh, best val QWK {best:.3f}")

    # ---- free training state, reload best checkpoint, evaluate ----
    del model, opt, sched
    torch.cuda.empty_cache()
    model =AutoModelForSequenceClassification.from_pretrained(run_dir / "model", dtype=torch.float32).to(dev)
    test_pred = predict(model, DataLoader(Essays(test, tok, a.max_len), batch_size=a.batch, collate_fn=collate(tok)), dev)
    test_res = score_rows(test, test_pred, float("nan"))
    test_res.to_csv(run_dir / "test_heldout.csv", index=False)
    train_info["test_qwk"] = cohen_kappa_score(test_res.human, test_res.pred, weights="quadratic")
    train_info["test_n"] = len(test)
    print(f"[test] held-out n={len(test)} QWK={train_info['test_qwk']:.3f}")

    summary = []
    for d in a.infer_devices:
        for bs in a.infer_batches:
            entry, res = inference_run(model, tok, pilot, d, bs, a.idle_secs, a.max_len)
            entry["device"] = "gpu" if d == "cuda" else "cpu"
            res.to_csv(run_dir / f"deberta-finetuned_bs{bs}__{entry['device']}.csv", index=False)
            summary.append(entry)

    (run_dir / "train.json").write_text(json.dumps(train_info, indent=2, default=str), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in s.items() if k not in ("idle", "run")} for s in summary]) \
        .to_csv(run_dir / "summary.csv", index=False)
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
