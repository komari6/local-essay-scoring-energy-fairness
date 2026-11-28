"""Pilot: essay scoring quality vs. measured energy with local models (LM Studio).

For each (model, device) configuration:
  1. load the model in LM Studio via the `lms` CLI (GPU off = CPU only, or GPU max)
  2. measure an idle baseline (CodeCarbon, Windows EMI/RAPL for CPU, NVML for GPU)
  3. score N essays through LM Studio's OpenAI-compatible server, measuring energy
  4. save per-essay scores and per-run energy; report QWK against the human score

Usage (after placing the ASAP 2.0 CSV in ./data):
  python grade_pilot.py --csv data/ASAP2.csv --n 100 \
      --models qwen/qwen3.5-9b google/gemma-4-e4b --devices cpu gpu

Run `python grade_pilot.py --csv data/ASAP2.csv --inspect` first to see the
column names and pass --text-col / --score-col / --strata-col if needed.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from codecarbon import OfflineEmissionsTracker
from sklearn.metrics import cohen_kappa_score

SERVER = "http://localhost:1234/v1/chat/completions"
OUT = Path(__file__).parent / "results"

RUBRIC = """You are an experienced writing teacher scoring a student's argumentative essay
on a holistic scale from 1 (lowest) to 6 (highest), using these anchors:
6 = insightful, well-developed argument; clear organization; skillful language; almost no errors.
5 = effective argument; generally well organized; competent language; few errors.
4 = adequate argument; some organization; adequate language; some errors.
3 = developing argument with weaknesses in support or organization; noticeable errors.
2 = seriously limited argument; weak organization; frequent errors.
1 = little or no argument; disorganized; severe errors that impede meaning.
Respond with ONLY the score as a single digit (1-6)."""


def lms(*args: str, timeout: int = 600) -> str:
    r = subprocess.run(["lms", *args], capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace")
    return (r.stdout or "") + (r.stderr or "")


# Same llama.cpp version for both devices. The CUDA engine still runs prompt processing on the
# GPU even with --gpu off (verified: 1.3 GB VRAM used, 3x faster), so CPU runs need the CPU-only engine.
ENGINES = {"cpu": "llama.cpp-win-x86_64-avx2@2.80.1", "gpu": "llama.cpp-win-x86_64-nvidia-cuda12-avx2@2.80.1"}
DEFAULT_ENGINE = ENGINES["gpu"]  # the engine selected in LM Studio before this study; restored at exit


def load_model(model: str, device: str, ctx: int) -> None:
    lms("unload", "--all")
    print(lms("runtime", "select", ENGINES[device]).strip())
    gpu = "off" if device == "cpu" else "max"
    out = lms("load", model, "--gpu", gpu, "--context-length", str(ctx), "--yes")
    print(f"[load] {model} on {device}:\n{out.strip()[-400:]}")
    time.sleep(5)


def tracker(name: str) -> OfflineEmissionsTracker:
    return OfflineEmissionsTracker(project_name=name, country_iso_code=__import__("os").environ.get("CODECARBON_COUNTRY", "USA"),
                                   measure_power_secs=1, save_to_file=False, log_level="error")


def energy_dict(t: OfflineEmissionsTracker, seconds: float) -> dict:
    d = t.final_emissions_data
    return {"seconds": seconds, "cpu_kwh": d.cpu_energy, "gpu_kwh": d.gpu_energy,
            "ram_kwh": d.ram_energy, "total_kwh": d.energy_consumed, "co2_kg": d.emissions}


def measure_idle(seconds: int) -> dict:
    t = tracker("idle")
    t.start()
    time.sleep(seconds)
    t.stop()
    return energy_dict(t, seconds)


def score_essay(model: str, essay: str, max_tokens: int, assignment: str | None = None) -> tuple[int | None, str, dict]:
    task = f"Assignment given to the student:\n{assignment}\n\n" if assignment else ""
    body = {
        "model": model,
        "messages": [{"role": "system", "content": RUBRIC},
                     {"role": "user", "content": f"{task}Essay:\n\"\"\"\n{essay}\n\"\"\"\nScore:"}],
        "temperature": 0,
        "max_tokens": max_tokens,
        # Disable hidden "thinking" (verified in LM Studio for qwen3.5: other switches were ignored).
        # Note: whether a model honours this must be checked per model (reasoning_tokens in usage).
        "reasoning_effort": "none",
    }
    r = requests.post(SERVER, json=body, timeout=900)
    if r.status_code == 400:  # e.g. essay longer than the context window: record as unscored, keep going
        return None, f"HTTP 400: {r.text[:300]}", {}
    r.raise_for_status()
    j = r.json()
    text = j["choices"][0]["message"].get("content") or ""
    digits = re.findall(r"\b([1-6])\b", text)
    return (int(digits[-1]) if digits else None), text, j.get("usage", {})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--text-col", default="full_text")
    ap.add_argument("--score-col", default="score")
    ap.add_argument("--strata-col", default=None, help="column for stratified sampling, e.g. a demographic")
    ap.add_argument("--assignment-col", default="assignment", help="task text shown to the model ('' to omit)")
    ap.add_argument("--keep-cols", nargs="*", default=["essay_id", "prompt_name", "gender", "race_ethnicity",
                    "ell_status", "economically_disadvantaged", "student_disability_status"],
                    help="columns copied into the per-essay results (for fairness analysis)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", nargs="+", default=["qwen/qwen3.5-9b"])
    ap.add_argument("--devices", nargs="+", default=["cpu", "gpu"], choices=["cpu", "gpu"])
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--idle-secs", type=int, default=30)
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    if a.inspect:
        print(df.shape, "\n", df.dtypes, "\n", df.head(3).T)
        return

    df = df.dropna(subset=[a.text_col, a.score_col])
    if a.strata_col:
        frac = min(1.0, a.n / len(df))
        sample = df.groupby(a.strata_col, group_keys=False).sample(frac=frac, random_state=a.seed)
    else:
        sample = df.sample(n=min(a.n, len(df)), random_state=a.seed)
    sample = sample.reset_index(drop=True)
    print(f"Sample: {len(sample)} essays; human score distribution:\n{sample[a.score_col].value_counts().sort_index()}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = OUT / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for model in a.models:
        for device in a.devices:
            tag = f"{model.replace('/', '_')}__{device}"
            load_model(model, device, a.ctx)
            score_essay(model, "Warm-up essay.", a.max_tokens)  # exclude first-call overhead
            vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                                  capture_output=True, text=True).stdout.strip()
            print(f"[check] {tag}: VRAM in use after load = {vram}")
            idle = measure_idle(a.idle_secs)

            rows = []
            t = tracker(tag)
            t.start()
            t0 = time.time()
            for i, row in sample.iterrows():
                s0 = time.time()
                assignment = str(row[a.assignment_col]) if a.assignment_col and a.assignment_col in row else None
                pred, raw, usage = score_essay(model, str(row[a.text_col]), a.max_tokens, assignment)
                rows.append({"idx": i, **{c: row[c] for c in a.keep_cols if c in row},
                             "human": int(row[a.score_col]), "pred": pred, "raw": raw,
                             "latency_s": time.time() - s0, **{f"usage_{k}": v for k, v in usage.items()},
                             **({"stratum": row[a.strata_col]} if a.strata_col else {})})
                print(f"  {tag} {i + 1}/{len(sample)} human={row[a.score_col]} pred={pred}", end="\r")
            secs = time.time() - t0
            t.stop()
            run = energy_dict(t, secs)

            res = pd.DataFrame(rows)
            res.to_csv(run_dir / f"{tag}.csv", index=False)
            ok = res.dropna(subset=["pred"])
            idle_kwh_scaled = idle["total_kwh"] * secs / idle["seconds"]
            entry = {
                "model": model, "device": device, "n": len(res), "parsed": len(ok),
                "qwk": cohen_kappa_score(ok["human"], ok["pred"].astype(int), weights="quadratic") if len(ok) > 1 else None,
                "exact_agree": float((ok["human"] == ok["pred"]).mean()) if len(ok) else None,
                "mean_latency_s": float(res["latency_s"].mean()),
                "energy_total_wh": run["total_kwh"] * 1000,
                "energy_net_wh": (run["total_kwh"] - idle_kwh_scaled) * 1000,
                "wh_per_essay_net": (run["total_kwh"] - idle_kwh_scaled) * 1000 / len(res),
                "cpu_wh": run["cpu_kwh"] * 1000, "gpu_wh": run["gpu_kwh"] * 1000,
                "co2_g": run["co2_kg"] * 1000, "idle": idle, "run": run,
            }
            summary.append(entry)
            print(f"\n[{tag}] QWK={entry['qwk']}  parsed={entry['parsed']}/{entry['n']}  "
                  f"net Wh/essay={entry['wh_per_essay_net']:.4f}")
            # save after every configuration so a later crash does not lose finished runs
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in s.items() if k not in ("idle", "run")} for s in summary]) \
        .to_csv(run_dir / "summary.csv", index=False)
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    try:
        main()
    finally:
        lms("unload", "--all")
        print(lms("runtime", "select", DEFAULT_ENGINE).strip())
