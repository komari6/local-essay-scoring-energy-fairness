"""Q10: essays whose score changed between configurations, by device and engine build, with exact 95% intervals.

Request: P/state/r1_analysis_requests.md Q10 (from panel_synthesis__r1.md C10).
mirrors: paper/registry.py:283-290 (merge GPU and CPU per-essay files of run 1 on essay_id; share with pred_g != pred_c)
         and registry.py:127-141 (repeats 2 and 3 against run 1).
Configurations (engine build from the run logs: pilot/run_2b_log.txt, run_cpu2_log_a.txt, run_cpu2_log_b.txt,
results/extra_logs/repeat{2,3}_llm.txt; the earliest runs predate explicit selection and used the default CUDA build,
grade_pilot.py:56-57, and the invalid run's README states the CUDA engine):
  A = GPU offload max, CUDA build (llama.cpp-win-x86_64-nvidia-cuda12-avx2@2.80.1)      - run 1 GPU files
  B = GPU offload off, CPU-only build (llama.cpp-win-x86_64-avx2@2.80.1)                - run 1 CPU files
  C = GPU offload off, CUDA build: prompt processing still on the GPU (1.3 GB VRAM)    - results/20261123-083251_INVALID_cpu-used-gpu
      (Qwen3.5-9B and Gemma-4-E4B only). Used here only to separate device from build; it is excluded from the paper's figures.
Intervals: Clopper-Pearson exact 95% (scipy binomtest), n = 100 essays.

What each result can and cannot support (one line each):
  r1.q10.<m>.A_vs_B.n_changed  - the paper's 12-of-100 (Qwen3.5-9B) etc., with exact CI: a device-plus-build difference.
  r1.q10.<m>.A_vs_C / C_vs_B   - EXPLORATORY: C shares A's build and B's offload setting; if A-C changes are few and C-B many,
                                 the build, not the device, drives the change. One run of C, 100 essays: suggestive only;
                                 C still used the GPU for prompt processing, so it is not a clean "CPU with CUDA build".
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

import _common as C  # noqa: E402

out = C.Out("10_score_changes.txt", __doc__.split("\n")[0] + "\nSource: 10_score_changes.py; n = 100 essays per comparison.")
R = C.R
STEM = {"qwen9b": "qwen_qwen3.5-9b", "gemma": "google_gemma-4-e4b", "qwen4b": "qwen_qwen3.5-4b", "qwen2b": "qwen_qwen3.5-2b"}
files = {f.stem: f for d in C.PILOT_DIRS for f in (R / d).glob("*__*.csv")}
INV = R / "20261123-083251_INVALID_cpu-used-gpu"


def load(f):
    return pd.read_csv(f)[["essay_id", "pred"]]


def compare(a, b, tag):
    j = a.merge(b, on="essay_id", suffixes=("_a", "_b"))
    assert len(j) == 100
    k = int((j.pred_a != j.pred_b).sum())
    ci = binomtest(k, len(j)).proportion_ci(0.95, method="exact")
    out.put(f"{tag}.n_changed", k)
    out.put(f"{tag}.pct", 100 * k / len(j))
    out.put(f"{tag}.ci_lo_pct", 100 * ci.low)
    out.put(f"{tag}.ci_hi_pct", 100 * ci.high)
    out.put(f"{tag}.n_up", int((j.pred_b > j.pred_a).sum()), "second config scored higher")
    out.put(f"{tag}.n_down", int((j.pred_b < j.pred_a).sum()))
    out.put(f"{tag}.max_absdiff", int((j.pred_a - j.pred_b).abs().max()))
    return k


out.note("A = GPU + CUDA build; B = CPU-only + AVX2 build (both run 1).")
for m, s in STEM.items():
    A, B = load(files[f"{s}__gpu"]), load(files[f"{s}__cpu"])
    k = compare(A, B, f"r1.q10.{m}.A_vs_B")
    assert abs(100 * k / 100 - C.reg_value(f"pilot.{m}.gpu_cpu_diff_pct")) < 1e-9
    out.put(f"asis.pilot.{m}.gpu_cpu_diff_pct", C.reg_value(f"pilot.{m}.gpu_cpu_diff_pct"), "registry value")

out.note("")
out.note("EXPLORATORY: C = offload off + CUDA build (invalid run), Qwen3.5-9B and Gemma-4-E4B only.")
for m in ["qwen9b", "gemma"]:
    s = STEM[m]
    A, B, Cc = load(files[f"{s}__gpu"]), load(files[f"{s}__cpu"]), load(INV / f"{s}__cpu.csv")
    compare(A, Cc, f"r1.q10.{m}.A_vs_C")
    compare(Cc, B, f"r1.q10.{m}.C_vs_B")

out.note("")
out.note("Repeats (same configuration, later session): changed scores against run 1, all 8 LLM configurations x 2 repeats")
tot = 0
for r in (2, 3):
    for m, s in STEM.items():
        for dev in ("gpu", "cpu"):
            j = load(files[f"{s}__{dev}"]).merge(load(R / f"repeat{r}-llm" / f"{s}__{dev}.csv"), on="essay_id")
            assert len(j) == 100
            tot += int((j.pred_x != j.pred_y).sum())
out.put("r1.q10.repeats.n_changed", tot, "over 16 LLM repeat runs x 100 essays")
ci = binomtest(0, 1600).proportion_ci(0.95, method="exact")
out.put("r1.q10.repeats.ci_hi_pct", 100 * ci.high, "upper 95% bound per essay-run if 0 of 1,600 changed")
out.write()
C.register(out)
