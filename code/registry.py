"""Numbers registry: recompute, from the raw result files, every quantity the manuscript cites.

Run:  ..\\pilot\\.venv\\Scripts\\python.exe registry.py      -> registry.json (+ printed table)
      ..\\pilot\\.venv\\Scripts\\python.exe registry.py --check draft.md
The --check mode verifies every {{key}}-tagged number in a draft against the registry.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import os

# Paths can be overridden (used by the public repository's reproduce.py); defaults = original layout.
P = Path(os.environ.get("REPRO_PILOT_DIR", Path(__file__).resolve().parent.parent / "pilot"))
R = P / "results"
DATA = Path(os.environ.get("ASAP_CSV", P.parent / "Data" / "ASAP2_train_sourcetexts.csv"))
sys.path.insert(0, str(P))
from fairness import analyse  # noqa: E402

PILOT_DIRS = ["20261123-082102", "20261123-084852", "20261123-090731", "20261123-093914"]
DEB = R / "deberta-20261125-141412"
TEST = {"deberta": DEB / "test_heldout.csv",
        "qwen9b": R / "20261125-175119" / "qwen_qwen3.5-9b__gpu.csv",
        "gemma": R / "20261125-193618" / "google_gemma-4-e4b__gpu.csv"}
SHORT = {"qwen/qwen3.5-2b": "qwen2b", "qwen/qwen3.5-4b": "qwen4b", "qwen/qwen3.5-9b": "qwen9b",
         "google/gemma-4-e4b": "gemma", "deberta-finetuned": "deberta"}


def qwk(h, p):
    return float(cohen_kappa_score(h, p, weights="quadratic"))


PILOT_ALLOC = {1: 8, 2: 27, 3: 27, 4: 22, 5: 8, 6: 8}  # make_sample.py allocation (floor of 8 per score level)


def review_checks(B: int = 2000) -> dict:
    """Analyses added after internal review AR11: ranking agreement, score-mix-matched QWK,
    paired bootstrap CIs for between-scorer differences in conditional score difference, reply parsing."""
    from scipy.stats import spearmanr
    rng = np.random.default_rng(42)
    out = {}
    d = {m: pd.read_csv(f) for m, f in TEST.items()}
    common = set.intersection(*[set(x.dropna(subset=["pred"]).essay_id) for x in d.values()])
    d = {m: x[x.essay_id.isin(common)].set_index("essay_id").sort_index() for m, x in d.items()}
    out["common.n"] = len(common)
    for m, x in d.items():
        out[f"spearman.{m}"] = float(spearmanr(x.human, x.raw if m == "deberta" else x.pred).statistic)
    h = d["deberta"].human
    by_level = {s: h[h == s].index.to_numpy() for s in PILOT_ALLOC}
    q = {m: [] for m in d}
    for _ in range(B):
        ids = np.concatenate([rng.choice(by_level[s], n, replace=False) for s, n in PILOT_ALLOC.items()])
        for m, x in d.items():
            s = x.loc[ids]
            q[m].append(qwk(s.human, s.pred.round().astype(int)))
    for m in d:
        a = np.array(q[m])
        out[f"matched.{m}.qwk"], out[f"matched.{m}.lo"], out[f"matched.{m}.hi"] = (
            float(a.mean()), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))

    def csd(x, mask):
        err = x.pred.round() - x.human
        return (err - err.groupby(x.human).transform("mean"))[mask].mean()

    base = d["deberta"]
    idx = base.index.to_numpy()
    for col, val, name in [("ell_status", "Yes", "ell"),
                           ("student_disability_status", "Identified as having disability", "disability"),
                           ("race_ethnicity", "Black/African American", "black")]:
        for other in ["qwen9b", "gemma"]:
            diffs = []
            for _ in range(B):
                bi = rng.choice(idx, len(idx), replace=True)
                xs = {m: d[m].loc[bi].reset_index(drop=True) for m in ("deberta", other)}
                mask = (xs["deberta"][col] == val).to_numpy()
                diffs.append(csd(xs[other], mask) - csd(xs["deberta"], mask))
            mask = (base[col] == val).to_numpy()
            k = f"csddiff.{other}_minus_deberta.{name}"
            out[k] = float(csd(d[other], mask) - csd(base, mask))
            out[k + ".lo"], out[k + ".hi"] = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
    for m in ["qwen9b", "gemma"]:
        raw = pd.read_csv(TEST[m]).raw.astype(str)
        out[f"parse.{m}.single_digit"] = int(raw.str.fullmatch(r"[1-6]").sum())
        out[f"parse.{m}.n"] = len(raw)
    return out


LC_N = [500, 1000, 2000, 5000, 10000]
LLMS = ["qwen2b", "qwen4b", "gemma", "qwen9b"]
# Repeat 2 of Gemma-4-E4B on the GPU: CPU package power was elevated during the idle window and the loop
# (background activity), so its net figure is reported but left out of net ranges.
DISTURBED = {(2, "gemma", "gpu")}


def extra_runs(reg: dict) -> dict:
    """Runs added on 2026-11-27: learning curve of the fine-tuned model, and two repeats of every
    energy measurement on the 100-essay sample (run 1 = the measurements already in `reg`)."""
    out: dict[str, float] = {}

    def js(d):
        return json.loads((R / d).read_text(encoding="utf-8"))

    # ---- repeats ----
    for r in (2, 3):
        for s in js(f"repeat{r}-llm/summary.json") + js(f"repeat{r}-deberta/summary.json"):
            m = SHORT[s["model"]]
            k = f"rep{r}.{m}.{s['device']}" + (f".bs{s['batch_size']}" if "batch_size" in s else "")
            out[k + ".qwk"] = s["qwk"]
            out[k + ".s_per_essay"] = s["mean_latency_s"]
            out[k + ".wh_net_per_essay"] = s["wh_per_essay_net"]
            out[k + ".wh_total_per_essay"] = s["energy_total_wh"] / s["n"]
            out[k + ".cpu_w"] = s["run"]["cpu_kwh"] * 3.6e6 / s["run"]["seconds"]
            out[k + ".idle_w"] = s["idle"]["total_kwh"] * 3.6e6 / s["idle"]["seconds"]
            out[k + ".idle_cpu_w"] = s["idle"]["cpu_kwh"] * 3.6e6 / s["idle"]["seconds"]

    def val(r, m, dev, q):
        src, pre = (reg, "pilot") if r == 1 else (out, f"rep{r}")
        return src[f"{pre}.deberta.{dev}.bs1.{q}"] if m == "deberta" else src[f"{pre}.{m}.{dev}.{q}"]

    # identical scores on repeated runs of one configuration?
    base = {f.name: f for d in PILOT_DIRS for f in (R / d).glob("*__*.csv")}
    changed = n_cfg = 0
    for r in (2, 3):
        for f in sorted((R / f"repeat{r}-llm").glob("*__*.csv")):
            j = pd.read_csv(base[f.name])[["essay_id", "pred"]].merge(pd.read_csv(f)[["essay_id", "pred"]], on="essay_id")
            assert len(j) == 100
            changed += int((j.pred_x != j.pred_y).sum()); n_cfg += 1
        for f in sorted((R / f"repeat{r}-deberta").glob("*__*.csv")):
            j = pd.read_csv(DEB / f.name).merge(pd.read_csv(f), on="essay_id")
            assert len(j) == 100
            changed += int((j.pred_x != j.pred_y).sum()); n_cfg += 1
            out["rep.deberta.raw_maxdiff"] = max(out.get("rep.deberta.raw_maxdiff", 0.0), float((j.raw_x - j.raw_y).abs().max()))
    out["rep.score_changes"] = changed
    out["rep.n_repeat_runs"] = n_cfg
    # ranges over the three runs, per configuration
    for m in LLMS + ["deberta"]:
        for dev in ("gpu", "cpu"):
            for q, name in [("wh_net_per_essay", "net"), ("wh_total_per_essay", "total"), ("s_per_essay", "s")]:
                v = [val(r, m, dev, q) for r in (1, 2, 3) if not (name == "net" and (r, m, dev) in DISTURBED)]
                out[f"range.{m}.{dev}.{name}.min"], out[f"range.{m}.{dev}.{name}.max"] = min(v), max(v)
    # power state of the two sessions (CPU-only runs of the prompted models)
    s1 = [reg[f"pilot.{m}.cpu.cpu_w"] for m in LLMS]
    s2 = [out[f"rep{r}.{m}.cpu.cpu_w"] for r in (2, 3) for m in LLMS]
    out["rep.cpu_w.first.min"], out["rep.cpu_w.first.max"] = min(s1), max(s1)
    out["rep.cpu_w.later.min"], out["rep.cpu_w.later.max"] = min(s2), max(s2)
    slow = [100 * (out[f"rep{r}.{m}.cpu.s_per_essay"] / reg[f"pilot.{m}.cpu.s_per_essay"] - 1) for r in (2, 3) for m in LLMS]
    out["rep.cpu_slowdown_pct.min"], out["rep.cpu_slowdown_pct.max"] = min(slow), max(slow)
    gl = [100 * abs(out[f"rep{r}.{m}.gpu.s_per_essay"] / reg[f"pilot.{m}.gpu.s_per_essay"] - 1) for r in (2, 3) for m in LLMS]
    out["rep.gpu_latency_maxdiff_pct"] = max(gl)
    # agreement of repeats 2 and 3 with each other (same session), total energy
    d23 = [100 * abs(out[f"rep2.{m}.{dev}.wh_total_per_essay"] / out[f"rep3.{m}.{dev}.wh_total_per_essay"] - 1)
           for m in LLMS for dev in ("gpu", "cpu") if (2, m, dev) not in DISTURBED]
    out["rep.total_23_maxdiff_pct"] = max(d23)
    n23 = [100 * abs(out[f"rep2.{m}.{dev}.wh_net_per_essay"] / out[f"rep3.{m}.{dev}.wh_net_per_essay"] - 1)
           for m in LLMS for dev in ("gpu", "cpu") if (2, m, dev) not in DISTURBED]
    out["rep.net_23_maxdiff_pct"] = max(n23)
    d1 = [100 * (1 - min(out[f"rep{r}.{m}.gpu.wh_total_per_essay"] for r in (2, 3) if (r, m, "gpu") not in DISTURBED)
                 / reg[f"pilot.{m}.gpu.wh_total_per_essay"]) for m in LLMS]
    out["rep.gpu_total_drop_pct.min"], out["rep.gpu_total_drop_pct.max"] = min(d1), max(d1)
    idle = [out[k] for k in out if k.endswith(".idle_w") and not k.startswith("rep2.gemma.gpu")]
    out["rep.idle_w.min"], out["rep.idle_w.max"] = min(idle), max(idle)
    out["rep.idle_cpu_w.others_max"] = max(out[k] for k in out if k.endswith(".idle_cpu_w") and not k.startswith("rep2.gemma.gpu"))
    # ratios and payback per run
    et_net, et_tot = reg["train.wh_net"], reg["train.wh_total"]
    rn, rt, rs = [], [], []
    for r in (1, 2, 3):
        rn.append(val(r, "qwen9b", "gpu", "wh_net_per_essay") / val(r, "deberta", "gpu", "wh_net_per_essay"))
        rt.append(val(r, "qwen9b", "gpu", "wh_total_per_essay") / val(r, "deberta", "gpu", "wh_total_per_essay"))
        rs.append(val(r, "qwen9b", "gpu", "s_per_essay") / val(r, "deberta", "gpu", "s_per_essay"))
    for name, v in [("net", rn), ("total", rt), ("speed", rs)]:
        out[f"ratio.range.{name}.gpu.qwen9b.min"], out[f"ratio.range.{name}.gpu.qwen9b.max"] = min(v), max(v)
    allr = {(kind, dev): [] for kind in ("net", "total") for dev in ("gpu", "cpu")}
    for m in LLMS:
        for dev in ("gpu", "cpu"):
            for kind, et, q in [("net", et_net, "wh_net_per_essay"), ("total", et_tot, "wh_total_per_essay")]:
                v = []
                for r in (1, 2, 3):
                    if kind == "net" and (r, m, dev) in DISTURBED:
                        continue
                    pb = et / (val(r, m, dev, q) - val(r, "deberta", dev, q))
                    if r > 1:
                        out[f"rep{r}.payback.{kind}.{dev}.{m}"] = pb
                    v.append(pb)
                out[f"payback.{kind}.{dev}.{m}.min"], out[f"payback.{kind}.{dev}.{m}.max"] = min(v), max(v)
                allr[(kind, dev)] += v
    for (kind, dev), v in allr.items():
        out[f"payback.range.{kind}.{dev}.min"], out[f"payback.range.{kind}.{dev}.max"] = min(v), max(v)

    v = [out[f"rep{r}.{m}.cpu.wh_net_per_essay"] / out[f"rep{r}.{m}.gpu.wh_net_per_essay"]
         for r in (2, 3) for m in LLMS if (r, m, "gpu") not in DISTURBED]
    out["rep.cpu_gpu_net_ratio.min"], out["rep.cpu_gpu_net_ratio.max"] = min(v), max(v)
    # ---- confusion matrices on the test set (row-normalised, %) ----
    for m, f in TEST.items():
        df = pd.read_csv(f).dropna(subset=["pred"])
        pr = df.pred.round().astype(int)
        out[f"test.{m}.within1_pct"] = 100 * float(((pr - df.human).abs() <= 1).mean())
        ct = pd.crosstab(df.human, pr, normalize="index") * 100
        for h in ct.index:
            for c in ct.columns:
                out[f"conf.{m}.h{h}.p{c}_pct"] = float(ct.loc[h, c])

    # ---- learning curve ----
    for n in LC_N:
        t = js(f"deberta-lc-n{n}/train.json")
        k = f"lc.n{n}"
        out[k + ".test_qwk"] = t["test_qwk"]
        out[k + ".val_qwk_best"] = t["best_val_qwk"]
        out[k + ".epochs"] = t["epochs"]
        out[k + ".minutes"] = t["run"]["seconds"] / 60
        out[k + ".wh_total"] = t["energy_total_wh"]
        out[k + ".wh_net"] = t["energy_net_wh"]
        out[k + ".idle_w"] = t["idle"]["total_kwh"] * 3.6e6 / t["idle"]["seconds"]
        out[k + ".lead_qwen9b"] = t["test_qwk"] - reg["test.qwen9b.qwk"]
        out[k + ".gap_to_full"] = reg["test.deberta.qwk"] - t["test_qwk"]
        out[k + ".energy_pct_of_full"] = 100 * t["energy_total_wh"] / reg["train.wh_total"]
        pb = [t["energy_total_wh"] / (val(r, "qwen9b", "gpu", "wh_total_per_essay") - val(r, "deberta", "gpu", "wh_total_per_essay"))
              for r in (1, 2, 3)]
        out[k + ".payback_total.qwen9b.min"], out[k + ".payback_total.qwen9b.max"] = min(pb), max(pb)
        assert t["test_n"] == reg["split.test"] and t["val_n"] == reg["split.val"]
        ids = set(pd.read_csv(R / f"deberta-lc-n{n}" / "split_train_ids.csv").essay_id)
        assert len(ids) == n and ids <= set(pd.read_csv(DEB / "split_train_ids.csv").essay_id)
        assert set(pd.read_csv(R / f"deberta-lc-n{n}" / "split_test_ids.csv").essay_id) == set(pd.read_csv(DEB / "split_test_ids.csv").essay_id)
    small = [out[f"lc.n{n}.test_qwk"] for n in (500, 1000, 2000)]
    out["lc.small.min"], out["lc.small.max"] = min(small), max(small)
    out["lc.full_idle_w"] = js(f"{DEB.name}/train.json")["idle"]["total_kwh"] * 3.6e6 / 30
    return out


def build() -> dict:
    reg: dict[str, float] = {}
    # ---- data ----
    full = pd.read_csv(DATA, usecols=["essay_id", "score", "full_text", "prompt_name"])
    reg["data.n_essays"] = len(full)
    reg["data.n_prompts"] = full.prompt_name.nunique()
    for s, c in full.score.value_counts().sort_index().items():
        reg[f"data.score{s}_pct"] = 100 * c / len(full)
    reg["data.mean_words"] = full.full_text.str.split().str.len().mean()
    w = full.full_text.str.split().str.len()
    reg["data.n_nbsp_padded"] = int(((full.full_text.str.len() / w) > 15).sum())
    reg["data.missing_econ"] = int(pd.read_csv(DATA, usecols=["economically_disadvantaged"]).economically_disadvantaged.isna().sum())
    tr = json.loads((DEB / "train.json").read_text(encoding="utf-8"))
    reg["split.train"], reg["split.val"], reg["split.test"] = tr["train_n"], tr["val_n"], tr["test_n"]
    reg["split.pilot"] = len(pd.read_csv(P / "data" / "pilot_sample_100.csv"))
    # share of test essays longer than DeBERTa's 512-token input (prompt name + essay, as in training)
    from transformers import AutoTokenizer
    # the fine-tuned checkpoint's tokenizer is identical to the base model's (it is saved unchanged)
    tok_src = DEB / "model" if (DEB / "model").exists() else "microsoft/deberta-v3-base"
    tok = AutoTokenizer.from_pretrained(str(tok_src))
    test_ids = set(pd.read_csv(DEB / "split_test_ids.csv").essay_id)
    tf = full[full.essay_id.isin(test_ids)]
    lens = [len(tok(p, e)["input_ids"]) for p, e in zip(tf.prompt_name.astype(str), tf.full_text.astype(str))]
    reg["data.test_truncated_pct"] = 100 * float(np.mean(np.array(lens) > 512))
    trunc = dict(zip(tf.essay_id, np.array(lens) > 512))
    dres = pd.read_csv(DEB / "test_heldout.csv")
    dres["trunc"] = dres.essay_id.map(trunc)
    for flag, name in [(True, "trunc"), (False, "full")]:
        s = dres[dres.trunc == flag]
        reg[f"trunc.{name}.qwk"] = qwk(s.human, s.pred)
        reg[f"trunc.{name}.bias"] = float((s.pred - s.human).mean())
        reg[f"trunc.{name}.mean_human"] = float(s.human.mean())

    # ---- pilot-100 LLM + DeBERTa summaries ----
    for d in PILOT_DIRS + [DEB.name]:
        for s in json.loads((R / d / "summary.json").read_text(encoding="utf-8")):
            m = SHORT[s["model"]]
            k = f"pilot.{m}.{s['device']}" + (f".bs{s['batch_size']}" if "batch_size" in s else "")
            reg[k + ".qwk"] = s["qwk"]
            reg[k + ".exact"] = s["exact_agree"]
            reg[k + ".s_per_essay"] = s["mean_latency_s"]
            reg[k + ".wh_net_per_essay"] = s["wh_per_essay_net"]
            reg[k + ".wh_total_per_essay"] = s["energy_total_wh"] / s["n"]
            reg[k + ".cpu_w"] = s["run"]["cpu_kwh"] * 3.6e6 / s["run"]["seconds"]
    for m in ["qwen2b", "qwen4b", "gemma", "qwen9b"]:
        reg[f"pilot.{m}.cpu_gpu_net_ratio"] = reg[f"pilot.{m}.cpu.wh_net_per_essay"] / reg[f"pilot.{m}.gpu.wh_net_per_essay"]
    # GPU vs CPU score disagreement (same model, temperature 0)
    files = {f.stem: f for d in PILOT_DIRS for f in (R / d).glob("*__*.csv")}
    for m, stem in [("qwen9b", "qwen_qwen3.5-9b"), ("gemma", "google_gemma-4-e4b"),
                    ("qwen4b", "qwen_qwen3.5-4b"), ("qwen2b", "qwen_qwen3.5-2b")]:
        g = pd.read_csv(files[f"{stem}__gpu"])[["essay_id", "pred"]]
        c = pd.read_csv(files[f"{stem}__cpu"])[["essay_id", "pred"]]
        j = g.merge(c, on="essay_id", suffixes=("_g", "_c"))
        reg[f"pilot.{m}.gpu_cpu_diff_pct"] = 100 * (j.pred_g != j.pred_c).mean()
        reg[f"pilot.{m}.gpu_cpu_max_absdiff"] = float((j.pred_g - j.pred_c).abs().max())

    g = pd.read_csv(DEB / "deberta-finetuned_bs1__gpu.csv")
    c = pd.read_csv(DEB / "deberta-finetuned_bs1__cpu.csv")
    reg["pilot.deberta.gpu_cpu_diff_pct"] = 100 * float((g.pred != c.pred).mean())
    reg["pilot.deberta.gpu_cpu_raw_maxdiff"] = float((g.raw - c.raw).abs().max())
    # ---- training ----
    reg["train.minutes"] = tr["run"]["seconds"] / 60
    reg["train.wh_total"] = tr["energy_total_wh"]
    reg["train.wh_net"] = tr["energy_net_wh"]
    reg["train.val_qwk_best"] = tr["best_val_qwk"]
    reg["train.epochs"] = tr["epochs"]
    reg["train.co2_g"] = tr["run"]["co2_kg"] * 1000

    # ---- test-2003 quality + fairness ----
    for m, f in TEST.items():
        df = pd.read_csv(f).dropna(subset=["pred"]).reset_index(drop=True)
        df["pred"] = df.pred.astype(float)
        reg[f"test.{m}.n"] = len(df)
        reg[f"test.{m}.qwk"] = qwk(df.human, df.pred.round().astype(int))
        reg[f"test.{m}.exact"] = float((df.pred.round() == df.human).mean())
        reg[f"test.{m}.smd"] = float((df.pred.mean() - df.human.mean()) / df.human.std(ddof=1))
        reg[f"test.{m}.pred6_n"] = int((df.pred.round() == 6).sum())
        t = analyse(df, 30, 2000, 42)
        for _, r in t.iterrows():
            v = re.sub(r"[^a-z]+", "_", str(r.value).lower()).strip("_")
            for col in ["cond_bias", "cb_lo", "cb_hi", "qwk", "smd"]:
                reg[f"fair.{m}.{r.group}.{v}.{col}"] = float(r[col])
            reg[f"fair.{m}.{r.group}.{v}.n"] = int(r.n)
        big = t[t.n >= 30]
        reg[f"fair.{m}.max_qwk_gap"] = float(big.qwk.max() - big.qwk.min())
        big = t[t.n >= 30]
        reg[f"corr.mean_cb.{m}"] = float(np.corrcoef(big.mean_human, big.cond_bias)[0, 1])
        if m == "deberta":
            def gm(g, v):
                return float(t[(t.group == g) & (t.value == v)].mean_human.iloc[0])
            reg["mean.disability"] = gm("student_disability_status", "Identified as having disability")
            reg["mean.ell"] = gm("ell_status", "Yes")
            reg["mean.asian"] = gm("race_ethnicity", "Asian/Pacific Islander")
    for m, pk in [("deberta", "pilot.deberta.gpu.bs1.qwk"), ("qwen9b", "pilot.qwen9b.gpu.qwk"), ("gemma", "pilot.gemma.gpu.qwk")]:
        reg[f"drop.{m}"] = reg[pk] - reg[f"test.{m}.qwk"]
    reg.update(review_checks())
    # LLM energy on the test set
    gem = json.loads((R / "20261125-193618" / "summary.json").read_text(encoding="utf-8"))[0]
    reg["test.gemma.wh_net_per_essay"] = gem["wh_per_essay_net"]
    reg["test.gemma.wh_total_per_essay"] = gem["energy_total_wh"] / gem["n"]
    reg["test.gemma.s_per_essay"] = gem["mean_latency_s"]
    log = (R / "20261125-175119" / "run_log_qwen9b_and_gemma_crash.txt").read_text(encoding="utf-8", errors="replace")
    reg["test.qwen9b.wh_net_per_essay"] = float(re.search(r"qwen_qwen3.5-9b__gpu\] QWK=[\d.]+ .*?net Wh/essay=([\d.]+)", log).group(1))
    reg["test.qwen9b.s_per_essay"] = float(pd.read_csv(TEST["qwen9b"]).latency_s.mean())

    # ---- payback (essays) = training energy / per-essay saving, same device ----
    d_g = reg["pilot.deberta.gpu.bs1.wh_net_per_essay"]
    d_c = reg["pilot.deberta.cpu.bs1.wh_net_per_essay"]
    for m in ["qwen2b", "qwen4b", "gemma", "qwen9b"]:
        reg[f"payback.net.gpu.{m}"] = reg["train.wh_net"] / (reg[f"pilot.{m}.gpu.wh_net_per_essay"] - d_g)
        reg[f"payback.net.cpu.{m}"] = reg["train.wh_net"] / (reg[f"pilot.{m}.cpu.wh_net_per_essay"] - d_c)
        reg[f"payback.total.gpu.{m}"] = reg["train.wh_total"] / (reg[f"pilot.{m}.gpu.wh_total_per_essay"] - reg["pilot.deberta.gpu.bs1.wh_total_per_essay"])
        reg[f"payback.total.cpu.{m}"] = reg["train.wh_total"] / (reg[f"pilot.{m}.cpu.wh_total_per_essay"] - reg["pilot.deberta.cpu.bs1.wh_total_per_essay"])
    for m in ["qwen9b", "gemma"]:
        reg[f"payback.net.gpu_testenergy.{m}"] = reg["train.wh_net"] / (reg[f"test.{m}.wh_net_per_essay"] - d_g)
    for dev, dd in [("gpu", d_g), ("cpu", d_c)]:
        ratios = [reg[f"pilot.{m}.{dev}.wh_net_per_essay"] / dd for m in ["qwen2b", "qwen4b", "gemma", "qwen9b"]]
        reg[f"ratio.energy.{dev}.min"], reg[f"ratio.energy.{dev}.max"] = min(ratios), max(ratios)
    reg["groups.n30"] = sum(1 for k in reg if k.startswith("fair.deberta.") and k.endswith(".n") and reg[k] >= 30)
    inv = {s["model"]: s for s in json.loads((R / "20261123-083251_INVALID_cpu-used-gpu" / "summary.json").read_text(encoding="utf-8"))}
    reg["invalid.qwen9b.s_per_essay"] = inv["qwen/qwen3.5-9b"]["mean_latency_s"]
    reg["invalid.qwen9b.speedup"] = reg["pilot.qwen9b.cpu.s_per_essay"] / reg["invalid.qwen9b.s_per_essay"]
    reg["ratio.energy.gpu.qwen9b_over_deberta"] =reg["pilot.qwen9b.gpu.wh_net_per_essay"] / d_g
    reg["ratio.speed.gpu.qwen9b_over_deberta"] = reg["pilot.qwen9b.gpu.s_per_essay"] / reg["pilot.deberta.gpu.bs1.s_per_essay"]
    reg["ratio.energy.cpu.qwen9b_over_deberta"] = reg["pilot.qwen9b.cpu.wh_net_per_essay"] / d_c
    reg["ratio.speed.cpu.qwen9b_over_deberta"] = reg["pilot.qwen9b.cpu.s_per_essay"] / reg["pilot.deberta.cpu.bs1.s_per_essay"]
    reg["ratio.total.gpu.qwen9b_over_deberta"] = reg["pilot.qwen9b.gpu.wh_total_per_essay"] / reg["pilot.deberta.gpu.bs1.wh_total_per_essay"]
    reg.update(extra_runs(reg))
    return {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in reg.items()}


def check(draft: Path, reg: dict) -> int:
    """Every number written as  0.795{{test.deberta.qwk}}  must match the registry at its printed precision."""
    bad = 0
    text = draft.read_text(encoding="utf-8")
    hits = re.findall(r"(−?-?[\d,]*\.?\d+)\s*(%?)\{\{([\w.]+)(?:\|(\w+))?\}\}", text)
    for num, pct, key, fmt in hits:
        if key not in reg:
            print(f"UNKNOWN KEY  {key}"); bad += 1; continue
        claimed = float(num.replace(",", "").replace("−", "-"))
        dec = len(num.split(".")[1]) if "." in num else 0
        val = reg[key]
        ok = abs(round(val, dec) - claimed) <= 10 ** -dec * 0.51 or (dec == 0 and abs(val - claimed) / max(abs(val), 1) < 0.02)
        if not ok:
            print(f"MISMATCH  {key}: text {num} vs registry {val:.4f}"); bad += 1
    print(f"{len(hits)} tagged numbers checked, {bad} problems")
    return bad


if __name__ == "__main__":
    reg = build()
    out = Path(__file__).with_name("registry.json")
    out.write_text(json.dumps(reg, indent=1), encoding="utf-8")
    if len(sys.argv) > 2 and sys.argv[1] == "--check":
        sys.exit(1 if check(Path(sys.argv[2]), reg) else 0)
    for k, v in reg.items():
        if not k.startswith("fair."):
            print(f"{k:50s} {v:.4f}" if isinstance(v, float) else f"{k:50s} {v}")
    print(f"\n{len(reg)} quantities -> {out}")
