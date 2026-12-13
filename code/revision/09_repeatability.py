"""Q9: repeatability figures recomputed over every configuration, the list of every run left out of any figure
with its stated reason, an idle-CPU rule applied to all runs, and the unrounded ELL SMD.

Request: P/state/r1_analysis_requests.md Q9 (from panel_synthesis__r1.md B12, B13, C9).
mirrors: paper/registry.py:157-169 (rep.total_23_maxdiff_pct = max over LLM configs of 100 |rep2/rep3 - 1|, Gemma GPU
         left out via DISTURBED, DeBERTa not included; rep.gpu_total_drop_pct = 100 (1 - min(rep2, rep3)/run 1) per LLM,
         Gemma run 2 left out; idle ranges without rep2.gemma.gpu); per-essay energies registry.py:111-121, 270-279.
"As coded" rows reproduce those registry values; the "all" rows include every configuration and run.

What each result can and cannot support (one line each):
  r1.q9.total_23.*       - how close the two back-to-back runs were in total energy, per configuration and overall;
                           supports a corrected "within X%" with its coverage stated.
  r1.q9.gpu_drop.*       - later-session drop in GPU total energy per run, all runs included.
  r1.q9.idle_cpu_w.*     - idle-window CPU power of every run (incl. run 1 and training), so that an exclusion rule
                           can be stated and applied to all runs; it cannot say what caused the elevated draw.
  r1.q9.smd.deberta.ell  - the unrounded SMD behind "ELL students (+0.10)".
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
import json  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402

import _common as C  # noqa: E402

out = C.Out("09_repeatability.txt", __doc__.split("\n")[0] + "\nSource: 09_repeatability.py; percent values unrounded.")
R = C.R


def js(p):
    return json.loads(p.read_text(encoding="utf-8"))


runs = {}  # (run, model, device, bs) -> summary entry
for r, dirs in [(1, C.PILOT_DIRS + [C.DEB.name]), (2, ["repeat2-llm", "repeat2-deberta"]), (3, ["repeat3-llm", "repeat3-deberta"])]:
    for d in dirs:
        for s in js(R / d / "summary.json"):
            runs[(r, C.SHORT[s["model"]], s["device"], s.get("batch_size", 1))] = (d, s)
tot = {k: s["energy_total_wh"] / s["n"] for k, (_, s) in runs.items()}
net = {k: s["wh_per_essay_net"] for k, (_, s) in runs.items()}
CFG = [(m, dev, 1) for m in C.LLMS for dev in ("gpu", "cpu")] + [("deberta", dev, bs) for dev in ("gpu", "cpu") for bs in (1, 16)]

# ---- run 2 vs run 3 ----
out.note("Run 2 vs run 3 (same session), 100 |rep2/rep3 - 1| per configuration (registry.py:158-163 formula):")
d23 = {}
for m, dev, bs in CFG:
    a, b = tot[(2, m, dev, bs)], tot[(3, m, dev, bs)]
    na, nb = net[(2, m, dev, bs)], net[(3, m, dev, bs)]
    tag = f"{m}.{dev}" + (f".bs{bs}" if m == "deberta" else "")
    d23[tag] = (100 * abs(a / b - 1), 100 * abs(na / nb - 1))
    out.put(f"r1.q9.total_23.{tag}", d23[tag][0])
    out.put(f"r1.q9.net_23.{tag}", d23[tag][1])
asis = max(v[0] for t, v in d23.items() if not t.startswith("deberta") and t != "gemma.gpu")
assert abs(asis - C.reg_value("rep.total_23_maxdiff_pct")) < 1e-9
out.put("asis.rep.total_23_maxdiff_pct", asis, "as coded: LLMs only, Gemma GPU left out")
asis_n = max(v[1] for t, v in d23.items() if not t.startswith("deberta") and t != "gemma.gpu")
assert abs(asis_n - C.reg_value("rep.net_23_maxdiff_pct")) < 1e-9
out.put("asis.rep.net_23_maxdiff_pct", asis_n, "as coded")
out.put("r1.q9.total_23.max.llm_all", max(v[0] for t, v in d23.items() if not t.startswith("deberta")), "all 8 LLM configs")
out.put("r1.q9.total_23.max.all_bs1", max(v[0] for t, v in d23.items() if not t.endswith("bs16")), "8 LLM + 2 DeBERTa batch-1 configs")
out.put("r1.q9.total_23.max.all", max(v[0] for v in d23.values()), "all 12 configs incl. DeBERTa batch 16")
out.put("r1.q9.net_23.max.llm_all", max(v[1] for t, v in d23.items() if not t.startswith("deberta")), "all 8 LLM configs, incl. Gemma GPU")
out.put("r1.q9.net_23.max.all_bs1", max(v[1] for t, v in d23.items() if not t.endswith("bs16")))
out.put("r1.q9.total_23.max.cpu_llm", max(d23[f"{m}.cpu"][0] for m in C.LLMS))
out.put("r1.q9.total_23.max.gpu_llm", max(d23[f"{m}.gpu"][0] for m in C.LLMS), "incl. Gemma GPU")

# ---- later-session drop of GPU total energy, per run ----
out.note("")
out.note("Later-session change of GPU total energy, 100 (1 - run r / run 1), each run separately:")
drops = {}
for m in C.LLMS + ["deberta"]:
    for r in (2, 3):
        v = 100 * (1 - tot[(r, m, "gpu", 1)] / tot[(1, m, "gpu", 1)])
        drops[(m, r)] = v
        out.put(f"r1.q9.gpu_drop.{m}.run{r}", v)
    out.put(f"r1.q9.gpu_drop.{m}.mean23", 100 * (1 - (tot[(2, m, "gpu", 1)] + tot[(3, m, "gpu", 1)]) / 2 / tot[(1, m, "gpu", 1)]),
            "using the mean of runs 2 and 3")
llm = [v for (m, r), v in drops.items() if m != "deberta"]
out.put("r1.q9.gpu_drop.llm.min", min(llm), "all 8 LLM runs incl. Gemma run 2")
out.put("r1.q9.gpu_drop.llm.max", max(llm))
mean23 = [100 * (1 - (tot[(2, m, "gpu", 1)] + tot[(3, m, "gpu", 1)]) / 2 / tot[(1, m, "gpu", 1)]) for m in C.LLMS]
out.put("r1.q9.gpu_drop.llm.mean23.min", min(mean23)); out.put("r1.q9.gpu_drop.llm.mean23.max", max(mean23))
as_min = [100 * (1 - min(tot[(r, m, "gpu", 1)] for r in (2, 3) if (r, m, "gpu") not in C.DISTURBED) / tot[(1, m, "gpu", 1)]) for m in C.LLMS]
assert abs(min(as_min) - C.reg_value("rep.gpu_total_drop_pct.min")) < 1e-9 and abs(max(as_min) - C.reg_value("rep.gpu_total_drop_pct.max")) < 1e-9
out.put("asis.rep.gpu_total_drop_pct.min", min(as_min), "as coded: per model the larger drop of runs 2-3, Gemma run 2 left out")
out.put("asis.rep.gpu_total_drop_pct.max", max(as_min))

# ---- idle-window CPU power of every run, incl. run 1 and training ----
out.note("")
out.note("Idle-window CPU package power (W) of every energy measurement used in the paper:")
idle_rows = []
for k, (d, s) in sorted(runs.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3])):
    w = s["idle"]["cpu_kwh"] * 3.6e6 / s["idle"]["seconds"]
    idle_rows.append((f"run{k[0]}.{k[1]}.{k[2]}.bs{k[3]}", w, d))
for d in [C.DEB.name] + [f"deberta-lc-n{n}" for n in C.AR.LC_N]:
    t = js(R / d / "train.json")
    idle_rows.append((f"train.{d}", t["idle"]["cpu_kwh"] * 3.6e6 / t["idle"]["seconds"], d))
g = js(R / "20261125-193618" / "summary.json")[0]
idle_rows.append(("test.gemma.gpu", g["idle"]["cpu_kwh"] * 3.6e6 / g["idle"]["seconds"], "20261125-193618"))
for name, w, d in idle_rows:
    out.note(f"  {name:40s} {w:6.2f} W   ({d})")
ws = np.array([w for _, w, _ in idle_rows])
others = [w for n, w, _ in idle_rows if n != "run2.gemma.gpu.bs1"]
out.put("r1.q9.idle_cpu_w.n_runs", len(idle_rows), "batch-1 and batch-16 inference runs, 6 training runs, Gemma test run")
out.put("r1.q9.idle_cpu_w.median", float(np.median(ws)))
out.put("r1.q9.idle_cpu_w.max_others", max(others), "every run except repeat 2 of Gemma GPU, incl. run 1 and training")
out.put("r1.q9.idle_cpu_w.gemma_gpu_run2", dict((n, w) for n, w, _ in idle_rows)["run2.gemma.gpu.bs1"])
for thr in (15, 20):
    hit = [n for n, w, _ in idle_rows if w > thr]
    out.put(f"r1.q9.idle_cpu_w.n_above_{thr}", len(hit), "runs a rule 'idle CPU > %d W' would exclude: %s" % (thr, ", ".join(hit)))

# ---- exclusion list ----
out.note("")
out.note("Every run or value left out of any figure, with the stated reason:")
for f in sorted(R.glob("*/README.txt")):
    out.note(f"  {f.parent.name}: " + f.read_text(encoding="utf-8").strip().replace("\n", " "))
out.note("  deberta-20261123-223311: 1-epoch training run (micro-batch 4); README in data_repository/results_excluded says")
out.note("    step time 3x the clean epoch and peak memory at 6 GB, i.e. shared-memory spill; energy inflated (180.6 Wh).")
out.note("  deberta-20261123-145822: holds only split id files (no train.json, no predictions); no README; not used anywhere.")
out.note("  repeat 2, Gemma GPU (DISTURBED, registry.py:97-99): idle CPU 25.5 W. Left out of: every net range and net")
out.note("    payback/ratio range (registry.py:146,185); rep.total_23_maxdiff_pct AND rep.net_23_maxdiff_pct (the whole config,")
out.note("    total included, registry.py:159,162); rep.gpu_total_drop_pct (run 2 total, registry.py:164); rep.cpu_gpu_net_ratio")
out.note("    (registry.py:197); rep.idle_w and rep.idle_cpu_w.others_max (registry.py:167-169). Table IV note a states only")
out.note("    the net exclusion.")
out.note("  DeBERTa: not part of rep.total_23_maxdiff_pct, rep.net_23_maxdiff_pct, rep.gpu_total_drop_pct (LLMS only).")
out.note("  DeBERTa batch 16: not in any repeat range (batch-1 only, registry.py:125).")
out.note("  Test set: Gemma's one unscored essay (context overflow) left out of its statistics; Qwen3.5-9B test-run")
out.note("    summary.json absent, so its test-set total energy is not available (net from the log line only).")
out.note("  Invalid CPU run (20261123-083251) is used only for invalid.qwen9b.* (the 3.3x note in Section III-D).")

# ---- unrounded ELL SMD ----
out.note("")
out.put("r1.q9.smd.deberta.ell", C.reg_value("fair.deberta.ell_status.yes.smd"), "registry fair.deberta.ell_status.yes.smd; prints as 0.102")
out.write()
C.register(out)
