"""Extra experiments (2026-11-27): (1) learning curve of the fine-tuned encoder, (2) two more repeats of every
energy measurement on the 100-essay sample. Runs everything in sequence, because all of it needs the GPU alone."""
import math, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).parent
PY = sys.executable
FULL = str(HERE.parent / "Data" / "ASAP2_train_sourcetexts.csv")
RES = HERE / "results"
LOG = RES / "extra_logs"; LOG.mkdir(exist_ok=True)


def run(cmd, log):
    print(time.strftime("%H:%M:%S"), " ".join(map(str, cmd)), flush=True)
    with open(LOG / log, "w", encoding="utf-8") as f:
        r = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE))
    print("   exit", r.returncode, flush=True)
    return r.returncode


def newest(prefix, since):
    c = [d for d in RES.iterdir() if d.is_dir() and d.name.startswith(prefix) and d.stat().st_mtime >= since]
    return max(c, key=lambda d: d.stat().st_mtime) if c else None


subprocess.run(["lms", "unload", "--all"], capture_output=True)
# ---- 1) learning curve: epochs = max(2, ceil(4800 / n)) so that small training sets still get about 300 updates
for n in [500, 1000, 2000, 5000, 10000]:
    dst = RES / f"deberta-lc-n{n}"
    if dst.exists():
        continue
    ep = max(2, math.ceil(4800 / n)); t0 = time.time()
    rc = run([PY, "train_deberta.py", "--full", FULL, "--train-n", n, "--epochs", ep, "--batch", 2, "--grad-accum", 8,
              "--min-free-vram", 5.0, "--infer-devices", "cuda", "--infer-batches", 1], f"lc_n{n}.txt")
    d = newest("deberta-2", t0)
    if rc == 0 and d:
        shutil.rmtree(d / "model", ignore_errors=True)  # 700 MB each; predictions and energy are kept
        d.rename(dst)

# ---- 2) repeats 2 and 3 of the energy measurements on the 100-essay sample
subprocess.run(["lms", "server", "start"], capture_output=True)
for r in (2, 3):
    dst = RES / f"repeat{r}-deberta"
    if not dst.exists():
        run([PY, "repeat_deberta.py", "--full", FULL, "--model", RES / "deberta-20261125-141412" / "model", "--out", dst],
            f"repeat{r}_deberta.txt")
    dst = RES / f"repeat{r}-llm"
    if not dst.exists():
        t0 = time.time()
        rc = run([PY, "grade_pilot.py", "--csv", "data/pilot_sample_100.csv", "--n", 100, "--models", "qwen/qwen3.5-2b",
                  "qwen/qwen3.5-4b", "google/gemma-4-e4b", "qwen/qwen3.5-9b", "--devices", "gpu", "cpu"], f"repeat{r}_llm.txt")
        d = newest("2026", t0)
        if rc == 0 and d:
            d.rename(dst)
subprocess.run(["lms", "unload", "--all"], capture_output=True)
subprocess.run(["lms", "server", "stop"], capture_output=True)
print("ALL DONE", flush=True)
