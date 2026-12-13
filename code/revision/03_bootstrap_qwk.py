"""Q3: bootstrap 95% intervals for each scorer's test-set QWK and for paired QWK differences.

Request: P/state/r1_analysis_requests.md Q3 (from panel_synthesis__r1.md B9, C7).
mirrors: the paper's bootstrap settings = 2,000 resamples, numpy default_rng(42), 95% percentile interval,
         essays resampled with replacement and not stratified (pilot/fairness.py:33,47,54-55;
         paired version: paper/registry.py:47,78-87, rng.choice(idx, len(idx), replace=True) on the common essays).
         Test files and QWK on rounded predictions: registry.py:28-31,305-309.
Main row = iid essay resampling (the paper's design). Two further, labelled rows answer C7:
  strat  = resampling within each prompt (prompt counts fixed);
  clust  = prompt-cluster bootstrap (the 7 prompts resampled with replacement, all their essays kept);
           with only 7 clusters this interval is crude; it is a check, not a replacement.
Scorers: DeBERTa (2,003), Qwen3.5-9B (2,003), Gemma-4-E4B (2,002), DeBERTa trained on 500 essays (2,003;
results/deberta-lc-n500/test_heldout.csv), length baseline lin (2,003; from 01_length_baseline.py).
Pairs that include Gemma use the 2,002 common essays; the others use all 2,003.

What each result can and cannot support (one line each):
  r1.q3.<m>.qwk.lo/hi            - sampling uncertainty of each test QWK over essays (from this prompt mix);
                                   not uncertainty over new prompts, rater panels or runs.
  r1.q3.diff.<a>_minus_<b>.lo/hi - whether a scorer's QWK lead survives essay resampling on the same essays.
  r1.q3.deberta_n500.p_below_070 - share of resamples with QWK < 0.70; supports "0.754 is above 0.70" only for these essays.
  *.strat / *.clust              - sensitivity of the intervals to prompt structure (C7); clust is unreliable with 7 clusters.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _common as C  # noqa: E402

out = C.Out("03_bootstrap_qwk.txt", __doc__.split("\n")[0] + "\nSource: 03_bootstrap_qwk.py; B = 2000, seed 42, percentile intervals.")

# ---- per-essay rounded scores, aligned on the 2,003 test essays ----
base = C.load_test("deberta")[["essay_id", "prompt_name", "human"]].set_index("essay_id")
S = {}
for m in ["deberta", "qwen9b", "gemma", "deberta_n500"]:
    df = C.load_test(m).set_index("essay_id")
    S[m] = df.pred.round().reindex(base.index)
lb = pd.read_csv(C.OUT / "01_length_baseline_test_predictions.csv").set_index("essay_id")
S["len_lin"] = lb.lin.astype(float).reindex(base.index)
assert (lb.human.reindex(base.index) == base.human).all()
assert (C.load_test("deberta_n500").set_index("essay_id").human.reindex(base.index) == base.human).all()
H = base.human.to_numpy(int)
P = {m: s.to_numpy() for m, s in S.items()}  # NaN for Gemma's unscored essay


def qwk_cm(h, p):
    """Quadratic weighted kappa from integer 1-6 vectors (same value as sklearn's cohen_kappa_score)."""
    cm = np.bincount((h - 1) * 6 + (p - 1), minlength=36).reshape(6, 6).astype(float)
    n = cm.sum()
    i = np.arange(6)
    w = (i[:, None] - i[None, :]) ** 2
    exp = np.outer(cm.sum(1), cm.sum(0)) / n
    return 1 - (w * cm).sum() / (w * exp).sum()


# ---- as coded baseline rows ----
out.note("As-coded baseline rows (point estimates reproduce the registered values):")
for m, key in [("deberta", "test.deberta.qwk"), ("qwen9b", "test.qwen9b.qwk"), ("gemma", "test.gemma.qwk"),
               ("deberta_n500", "lc.n500.test_qwk")]:
    ok = ~np.isnan(P[m])
    v = qwk_cm(H[ok], P[m][ok].astype(int))
    assert abs(v - C.qwk(H[ok], P[m][ok].astype(int))) < 1e-12 and abs(v - C.reg_value(key)) < 1e-12, m
    out.put(f"asis.{key}", v, f"registry {key} = {C.reg_value(key):.6g}")

prompts = base.prompt_name.to_numpy()
designs = ["iid", "strat", "clust"]


def draws(idx: np.ndarray, design: str, rng) -> list[np.ndarray]:
    """B index vectors into idx positions."""
    n = len(idx)
    if design == "iid":
        return list(rng.integers(0, n, (C.B, n)))
    pr = prompts[idx]
    pos = {p: np.flatnonzero(pr == p) for p in np.unique(pr)}
    res = []
    for _ in range(C.B):
        if design == "strat":
            res.append(np.concatenate([v[rng.integers(0, len(v), len(v))] for v in pos.values()]))
        else:
            keys = list(pos)
            pick = rng.integers(0, len(keys), len(keys))
            res.append(np.concatenate([pos[keys[k]] for k in pick]))
    return res


all_idx = np.arange(len(H))
com_idx = np.flatnonzero(~np.isnan(P["gemma"]))
assert len(com_idx) == 2002
pairs = [("deberta", "qwen9b"), ("deberta", "gemma"), ("qwen9b", "gemma"), ("deberta_n500", "qwen9b"),
         ("deberta", "deberta_n500"), ("deberta_n500", "gemma"), ("len_lin", "qwen9b"), ("len_lin", "gemma"),
         ("deberta", "len_lin"), ("deberta_n500", "len_lin")]
for design in designs:
    rng = np.random.default_rng(C.SEED)
    D = {"all": draws(all_idx, design, rng), "com": draws(com_idx, design, rng)}
    suf = "" if design == "iid" else f".{design}"
    out.note("")
    out.note(f"Design: {design}" + (" (MAIN: the paper's design)" if design == "iid" else ""))
    for m in ["deberta", "qwen9b", "gemma", "deberta_n500", "len_lin"]:
        sel = com_idx if m == "gemma" else all_idx
        bs = np.array([qwk_cm(H[sel[b]], P[m][sel[b]].astype(int)) for b in D["com" if m == "gemma" else "all"]])
        est = qwk_cm(H[sel], P[m][sel].astype(int))
        out.put(f"r1.q3.{m}.qwk{suf}", est)
        out.put(f"r1.q3.{m}.qwk.lo{suf}", np.percentile(bs, 2.5))
        out.put(f"r1.q3.{m}.qwk.hi{suf}", np.percentile(bs, 97.5))
        if m == "deberta_n500":
            out.put(f"r1.q3.deberta_n500.p_below_070{suf}", float((bs < 0.70).mean()), "share of resamples with QWK < 0.70")
    for a, b in pairs:
        use_com = "gemma" in (a, b)
        sel = com_idx if use_com else all_idx
        dd = np.array([qwk_cm(H[sel[x]], P[a][sel[x]].astype(int)) - qwk_cm(H[sel[x]], P[b][sel[x]].astype(int))
                       for x in D["com" if use_com else "all"]])
        est = qwk_cm(H[sel], P[a][sel].astype(int)) - qwk_cm(H[sel], P[b][sel].astype(int))
        k = f"r1.q3.diff.{a}_minus_{b}"
        out.put(f"{k}{suf}", est, f"n = {len(sel)}")
        out.put(f"{k}.lo{suf}", np.percentile(dd, 2.5))
        out.put(f"{k}.hi{suf}", np.percentile(dd, 97.5))

out.note("")
out.note("Reference handling (C7): QWK has no separate reference; every resample recomputes both scorers' QWK on")
out.note("the same resampled essays. For the CSD bootstrap see 04_csd_contrasts.txt.")
out.write()
C.register(out)
