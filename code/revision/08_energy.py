"""Q8: energy from saved logs only - test-set energy, every scorer ratio per device, ratios without the fixed memory
estimate, absolute energy at stated volumes, and the payback endpoints exactly as computed.

Request: P/state/r1_analysis_requests.md Q8 (from panel_synthesis__r1.md A2, A4, A8, B14; B13 for the one row on
the excluded Gemma run).
mirrors: per-essay energies = paper/registry.py:111-121 and 270-279 (total = energy_total_wh / n; net = wh_per_essay_net,
         i.e. grade_pilot.py:178-182 and train_deberta.py:55-56: total minus the idle total scaled to the loop's
         duration); run sets = registry.py:27-28 (run 1) and 111-112 (repeat2-*, repeat3-*); DeBERTa = batch size 1
         rows (registry.py:125); exclusion rule DISTURBED = registry.py:99 (net only); payback = registry.py:171-194
         N* = E_t / (e_LLM - e_FT), same device and same run; ratios = registry.py:173-178.
"Measured only" = CPU package + GPU (CodeCarbon cpu_kwh + gpu_kwh), i.e. total without the memory estimate; its
net version subtracts the idle CPU + GPU energy scaled to the loop's duration. The memory estimate's wattage is
read from every run's ram_kwh / seconds.
Test set: Gemma-4-E4B from results/20261125-193618/summary.json; Qwen3.5-9B from the run log line only
("net Wh/essay=0.0127", 4 decimals) because that run directory has no summary.json (the run crashed later, on Gemma,
before the summary was rewritten; registry.py:337-339 reads the same line). DeBERTa: no metered test-set pass exists;
train_deberta.py:242-246 predicts the test set with no tracker running. Nothing is estimated for it here.
Volumes in (c) are assumptions stated in the output, not data.

What each result can and cannot support (one line each):
  r1.q8.test.*                - LLM test-set energy per essay, to set beside the device-sample values (A2); no DeBERTa value.
  r1.q8.ratio.<kind>.<dev>.<m>.min/max - every LLM/DeBERTa ratio over the three runs, total, net and measured-only;
                                supports stating the range by model and device; it is a 100-essay sample on one laptop.
  r1.q8.ram_w.*               - the fixed memory estimate's wattage (B14).
  r1.q8.abs.*                 - absolute energy per 1,000 essays and at stated volumes (A8); component energy, not wall-plug.
  r1.q8.payback.*             - exact payback endpoints (no rounding) and the measured-only variant.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _common as C  # noqa: E402

out = C.Out("08_energy.txt", __doc__.split("\n")[0] + "\nSource: 08_energy.py; Wh per essay unless stated; values unrounded (6 significant digits).")
R = C.R
MODELS = C.LLMS + ["deberta"]


def js(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def comp(s: dict) -> dict:
    """Per-essay components of one run entry."""
    run, idle, n = s["run"], s["idle"], s["n"]
    f = run["seconds"] / idle["seconds"]
    return {"total": run["total_kwh"] * 1000 / n,
            "net": (run["total_kwh"] - idle["total_kwh"] * f) * 1000 / n,
            "meas": (run["cpu_kwh"] + run["gpu_kwh"]) * 1000 / n,
            "meas_net": (run["cpu_kwh"] + run["gpu_kwh"] - (idle["cpu_kwh"] + idle["gpu_kwh"]) * f) * 1000 / n,
            "ram_w": run["ram_kwh"] * 3.6e6 / run["seconds"], "idle_ram_w": idle["ram_kwh"] * 3.6e6 / idle["seconds"],
            "s": s["mean_latency_s"], "net_logged": s["wh_per_essay_net"]}


E: dict = {}  # (run, model, device) -> components
for r, dirs in [(1, C.PILOT_DIRS + [C.DEB.name]), (2, ["repeat2-llm", "repeat2-deberta"]), (3, ["repeat3-llm", "repeat3-deberta"])]:
    for d in dirs:
        for s in js(R / d / "summary.json"):
            if s.get("batch_size", 1) != 1:
                continue
            E[(r, C.SHORT[s["model"]], s["device"])] = comp(s)
assert len(E) == 30
for v in E.values():
    assert abs(v["net"] - v["net_logged"]) < 1e-12

out.note("As-coded baseline rows:")
for k, key in [((1, "qwen9b", "gpu"), "pilot.qwen9b.gpu.wh_total_per_essay"), ((2, "gemma", "gpu"), "rep2.gemma.gpu.wh_net_per_essay")]:
    q = "total" if "total" in key else "net"
    assert abs(E[k][q] - C.reg_value(key)) < 1e-15
    out.put(f"asis.{key}", E[k][q], f"registry {key} = {C.reg_value(key):.6g}")
tr = js(C.DEB / "train.json")
out.put("asis.train.wh_total", tr["energy_total_wh"], f"registry train.wh_total = {C.reg_value('train.wh_total'):.6g}")

# ---- memory estimate wattage (B14) ----
ram = [v["ram_w"] for v in E.values()] + [v["idle_ram_w"] for v in E.values()]
out.note("")
out.put("r1.q8.ram_w.min", min(ram), "CodeCarbon memory estimate, W, over all 30 batch-1 runs and their idle windows")
out.put("r1.q8.ram_w.max", max(ram))
out.put("r1.q8.ram_w.train", tr["run"]["ram_kwh"] * 3.6e6 / tr["run"]["seconds"], "full training run")
idle_all = []
for r, dirs in [(1, C.PILOT_DIRS + [C.DEB.name]), (2, ["repeat2-llm", "repeat2-deberta"]), (3, ["repeat3-llm", "repeat3-deberta"])]:
    for d in dirs:
        for s in js(R / d / "summary.json"):
            if s.get("batch_size", 1) == 1:
                idle_all.append(s["idle"]["total_kwh"] * 3.6e6 / s["idle"]["seconds"])
out.put("r1.q8.ram_share_of_idle.min", min(ram) / max(idle_all), "memory estimate / measured idle total")
out.put("r1.q8.ram_share_of_idle.max", max(ram) / min(idle_all))

# ---- (a) test-set energy ----
out.note("")
out.note("(a) Test-set energy per essay (GPU configurations; no metered DeBERTa test-set pass exists)")
g = js(R / "20261125-193618" / "summary.json")[0]
gt = comp(g)
for q in ["total", "net", "meas", "meas_net", "s"]:
    out.put(f"r1.q8.test.gemma.{q}", gt[q])
out.put("r1.q8.test.gemma.n_denominator", g["n"], "per-essay figures divide by 2,003 requests incl. the unscored one")
log = (R / "20261125-175119" / "run_log_qwen9b_and_gemma_crash.txt").read_text(encoding="utf-8", errors="replace")
m = re.search(r"qwen_qwen3.5-9b__gpu\] QWK=[\d.]+ .*?net Wh/essay=([\d.]+)", log)
out.put("r1.q8.test.qwen9b.net", float(m.group(1)), "from the log line, 4 decimals only; total not saved")
qt = pd.read_csv(C.TEST["qwen9b"])
out.put("r1.q8.test.qwen9b.s", qt.latency_s.mean())
assert not (R / "20261125-175119" / "summary.json").exists()
for mm in ["qwen9b", "gemma"]:
    for q in ["net", "total"]:
        if mm == "qwen9b" and q == "total":
            continue
        lo, hi = C.reg_value(f"range.{mm}.gpu.{q}.min"), C.reg_value(f"range.{mm}.gpu.{q}.max")
        v = gt[q] if mm == "gemma" else float(m.group(1))
        out.note(f"  {mm} {q}: test {v:.5f} vs device-sample range [{lo:.5f}, {hi:.5f}] -> {'inside' if lo <= v <= hi else 'outside'}")
# sample comparability: words and prompt tokens, device sample vs test set
full = pd.read_csv(C.DATA, usecols=["essay_id", "full_text"])
full["words"] = full.full_text.str.split().str.len()
ws = full.set_index("essay_id").words
dev_ids = pd.read_csv(C.PILOT / "data" / "pilot_sample_100.csv").essay_id
out.put("r1.q8.words.device_sample.mean", ws.loc[dev_ids].mean())
out.put("r1.q8.words.test.mean", ws.loc[qt.essay_id].mean())
for mm, stem, dirr in [("qwen9b", "qwen_qwen3.5-9b__gpu.csv", "20261123-082102"), ("gemma", "google_gemma-4-e4b__gpu.csv", "20261123-082102")]:
    dv = pd.read_csv(R / dirr / stem).usage_prompt_tokens.mean()
    ts = pd.read_csv(C.TEST[mm]).usage_prompt_tokens.mean()
    out.put(f"r1.q8.prompt_tokens.{mm}.device_sample.mean", dv)
    out.put(f"r1.q8.prompt_tokens.{mm}.test.mean", ts, "mean over scored requests")

# ---- (b) ratios LLM / DeBERTa, same device, same run ----
out.note("")
out.note("(b) LLM / DeBERTa (batch 1) energy ratio per essay, same device and same run; min-max over the three runs.")
out.note("    net and meas_net exclude run 2 of Gemma GPU (DISTURBED, registry.py:99); total and meas use all three runs.")
KINDS = ["total", "net", "meas", "meas_net"]
allr = {}
for dev in ["gpu", "cpu"]:
    for mm in C.LLMS:
        for kind in KINDS:
            v = [E[(r, mm, dev)][kind] / E[(r, "deberta", dev)][kind] for r in (1, 2, 3)
                 if not (kind in ("net", "meas_net") and (r, mm, dev) in C.DISTURBED)]
            out.put(f"r1.q8.ratio.{kind}.{dev}.{mm}.min", min(v)); out.put(f"r1.q8.ratio.{kind}.{dev}.{mm}.max", max(v))
            allr.setdefault((kind, dev), {})[mm] = v
            if kind == "total" and dev == "gpu" and mm == "qwen9b":
                assert abs(min(v) - C.reg_value("ratio.range.total.gpu.qwen9b.min")) < 1e-9
                assert abs(max(v) - C.reg_value("ratio.range.total.gpu.qwen9b.max")) < 1e-9
        v = [E[(r, mm, dev)]["net"] / E[(r, "deberta", dev)]["net"] for r in (1, 2, 3) if (r, mm, dev) in C.DISTURBED]
        if v:
            out.put(f"r1.q8.ratio.net.{dev}.{mm}.excluded_run", v[0], "the excluded run, for reference")
for (kind, dev), dd in allr.items():
    usable = dd["qwen9b"] + dd["gemma"]
    every = sum(dd.values(), [])
    out.put(f"r1.q8.ratio.{kind}.{dev}.usable.min", min(usable), "Qwen3.5-9B and Gemma-4-E4B")
    out.put(f"r1.q8.ratio.{kind}.{dev}.usable.max", max(usable))
    out.put(f"r1.q8.ratio.{kind}.{dev}.all.min", min(every), "all four LLMs")
    out.put(f"r1.q8.ratio.{kind}.{dev}.all.max", max(every))

# ---- (c) absolute energy ----
out.note("")
out.note("(c) Absolute energy. Volumes (assumptions): class set = 30 essays; one teacher's year = 150 students x 6 essays")
out.note("    = 900; a school's year = 1,000 students x 6 essays = 6,000; an ASAP-2.0-size assessment = 24,728 essays.")
out.note("    Wh per 1,000 essays = 1,000 x per-essay Wh, min-max over the three runs (total and net as in Table IV).")
VOL = {"class30": 30, "teacher900": 900, "school6000": 6000, "asap24728": 24728}
for mm in MODELS:
    for dev in ["gpu", "cpu"]:
        for kind in ["total", "net"]:
            v = [E[(r, mm, dev)][kind] for r in (1, 2, 3) if not (kind == "net" and (r, mm, dev) in C.DISTURBED)]
            out.put(f"r1.q8.abs.{kind}.{dev}.{mm}.wh_per_1000.min", 1000 * min(v))
            out.put(f"r1.q8.abs.{kind}.{dev}.{mm}.wh_per_1000.max", 1000 * max(v))
            if kind == "total":
                out.put(f"r1.q8.abs.total.{dev}.{mm}.kwh_asap24728.max", 24728 * max(v) / 1000, "kWh, upper end")
idle_lo, idle_hi = C.reg_value("rep.idle_w.min"), C.reg_value("rep.idle_w.max")
out.note(f"Equivalents: measured idle draw of the components {idle_lo:.1f}-{idle_hi:.1f} W (repeat runs).")
for mm, dev in [("qwen9b", "gpu"), ("qwen9b", "cpu"), ("gemma", "gpu"), ("deberta", "gpu"), ("deberta", "cpu")]:
    hi = max(E[(r, mm, dev)]["total"] for r in (1, 2, 3))
    for vn, nv in VOL.items():
        out.put(f"r1.q8.abs.total.{dev}.{mm}.wh_{vn}.max", hi * nv, "Wh, upper end over runs")
    out.put(f"r1.q8.abs.total.{dev}.{mm}.idle_minutes_per_1000", 1000 * hi / idle_lo * 60, "minutes of the 55 W idle draw")
tw = tr["energy_total_wh"]
out.put("r1.q8.abs.train.wh_total", tw)
out.put("r1.q8.abs.train.idle_hours", tw / idle_hi, "hours of the measured idle draw (61 W)")
out.put("r1.q8.abs.train.idle_hours_lo", tw / idle_lo, "hours at 55 W")
for vn, nv in VOL.items():
    out.put(f"r1.q8.abs.deberta_gpu_incl_training.wh_{vn}", tw + nv * max(E[(r, 'deberta', 'gpu')]["total"] for r in (1, 2, 3)),
            "training once + GPU scoring, upper end")

# ---- (d) payback endpoints exactly as computed ----
out.note("")
out.note("(d) Payback endpoints (essays), exactly as computed by registry.py:171-194 (unrounded); and measured-only variant")
for kind in ["net", "total"]:
    for dev in ["gpu", "cpu"]:
        for e in ["min", "max"]:
            k = f"payback.range.{kind}.{dev}.{e}"
            out.put(f"asis.{k}", C.reg_value(k))
et_meas = (tr["run"]["cpu_kwh"] + tr["run"]["gpu_kwh"]) * 1000
f = tr["run"]["seconds"] / tr["idle"]["seconds"]
et_meas_net = (tr["run"]["cpu_kwh"] + tr["run"]["gpu_kwh"] - (tr["idle"]["cpu_kwh"] + tr["idle"]["gpu_kwh"]) * f) * 1000
assert abs(tr["energy_net_wh"] - C.reg_value("train.wh_net")) < 1e-9
out.put("r1.q8.train.wh_meas", et_meas, "training CPU + GPU only")
out.put("r1.q8.train.wh_meas_net", et_meas_net, "training CPU + GPU net of idle CPU + GPU")
ET = {"total": tw, "net": tr["energy_net_wh"], "meas": et_meas, "meas_net": et_meas_net}
for kind in KINDS:
    for dev in ["gpu", "cpu"]:
        allv = []
        for mm in C.LLMS:
            v = [ET[kind] / (E[(r, mm, dev)][kind] - E[(r, "deberta", dev)][kind]) for r in (1, 2, 3)
                 if not (kind in ("net", "meas_net") and (r, mm, dev) in C.DISTURBED)]
            out.put(f"r1.q8.payback.{kind}.{dev}.{mm}.min", min(v)); out.put(f"r1.q8.payback.{kind}.{dev}.{mm}.max", max(v))
            allv += v
        out.put(f"r1.q8.payback.{kind}.{dev}.all.min", min(allv)); out.put(f"r1.q8.payback.{kind}.{dev}.all.max", max(allv))
        if kind in ("total", "net"):
            assert abs(min(allv) - C.reg_value(f"payback.range.{kind}.{dev}.min")) < 1e-6
            assert abs(max(allv) - C.reg_value(f"payback.range.{kind}.{dev}.max")) < 1e-6
r2g = E[(2, "gemma", "gpu")]["net"] - E[(2, "deberta", "gpu")]["net"]
out.put("r1.q8.payback.net.gpu.gemma.run2_if_included", ET["net"] / r2g, "B13: the excluded run, if it were used")
# payback with the LLM test-set net energy (GPU), DeBERTa from the device sample (registry.py:349-350)
for mm in ["qwen9b", "gemma"]:
    k = f"payback.net.gpu_testenergy.{mm}"
    out.put(f"asis.{k}", C.reg_value(k), "LLM test-set net energy vs DeBERTa device-sample run 1")
out.put("r1.q8.payback.total.gpu.gemma.testenergy_run1", tw / (gt["total"] - E[(1, "deberta", "gpu")]["total"]),
        "Gemma test-set total vs DeBERTa device-sample run 1")
out.write()
C.register(out)
