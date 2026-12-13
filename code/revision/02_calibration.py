"""Q2: can the zero-shot LLM scores be calibrated from saved predictions without leakage?  EXPLORATORY.

Request: P/state/r1_analysis_requests.md Q2 (from panel_synthesis__r1.md A5; author decision, feasibility only).
mirrors: test files and rounded-score QWK = paper/registry.py:28-31,36-37,305-309; rounding/clipping =
         train_deberta.py:82-83; word count = registry.py:244; DeBERTa-500 = results/deberta-lc-n500/test_heldout.csv.

Feasibility. LLM scores exist for (i) the 2,003 test essays (Qwen3.5-9B; Gemma 2,002) and (ii) the 100 device-sample
essays, which are disjoint from the test set (train_deberta.py:98: the test set is drawn from essays outside the
device sample). They do not exist for any training essay. Two clean designs follow:
  D1 (main): split the test set at random into 500 calibration and 1,503 evaluation essays; fit on the 500, score
     the 1,503; repeat for 200 random splits (default_rng(42)). 500 matches the label budget of the 500-essay DeBERTa,
     which is evaluated on the same 1,503 essays in each split. No essay is used to fit and evaluate in one split.
  D2 (check): fit on the 100 device-sample essays (run 1 GPU predictions), each weighted by corpus share / sample
     share of its human score to undo the score floor, and evaluate on all test essays.
Calibrators (fitted on the calibration essays only):
  lin      : OLS  human ~ LLM score, rounded and clipped to 1-6
  lin_len  : OLS  human ~ LLM score + words
  map      : each LLM score level -> mean human score of the calibration essays at that level (lin where a level is unseen)
  len      : OLS  human ~ words (length alone, same 500 essays), for reference
This is not in the paper's plan; every number is exploratory and is evidence for a feasibility statement only.

What each result can and cannot support (one line each):
  r1.q2.d1.<m>.<cal>.qwk.mean - held-out QWK after a 500-essay calibration (mean over 200 splits, with 2.5-97.5% of
                                splits); supports "a post-hoc calibration on 500 scored essays would recover X";
                                it is one corpus, and the calibration essays come from the same prompts as the evaluation essays.
  r1.q2.d1.deberta_n500.qwk.mean - the 500-label fine-tuned rival on the same evaluation essays.
  r1.q2.d2.*                  - same with 100 externally sampled essays; small and reweighted, so coarse.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _common as C  # noqa: E402

out = C.Out("02_calibration.txt", __doc__.split("\n")[0] + "\nSource: 02_calibration.py. EXPLORATORY throughout.")

full = pd.read_csv(C.DATA, usecols=["essay_id", "score", "full_text"])
words = full.set_index("essay_id").full_text.str.split().str.len()
corpus_share = full.score.value_counts(normalize=True).sort_index()

base = C.load_test("deberta").set_index("essay_id")
T = pd.DataFrame({"human": base.human, "deberta": base.pred.round(),
                  "deberta_n500": C.load_test("deberta_n500").set_index("essay_id").pred.round().reindex(base.index),
                  "qwen9b": C.load_test("qwen9b").set_index("essay_id").pred.round().reindex(base.index),
                  "gemma": C.load_test("gemma").set_index("essay_id").pred.round().reindex(base.index),
                  "words": words.reindex(base.index)})
assert T.drop(columns="gemma").notna().all().all() and T.gemma.isna().sum() == 1
out.note("As-coded baseline rows:")
for m in ["qwen9b", "gemma"]:
    s = T.dropna(subset=[m])
    v = C.qwk(s.human.astype(int), s[m].astype(int))
    assert abs(v - C.reg_value(f"test.{m}.qwk")) < 1e-12
    out.put(f"asis.test.{m}.qwk", v, f"registry test.{m}.qwk = {C.reg_value(f'test.{m}.qwk'):.6g}")


def to_score(x):
    return np.clip(np.rint(x), 1, 6).astype(int)


def ols(X, y, w=None):
    X = np.c_[np.ones(len(X)), X]
    if w is None:
        return np.linalg.lstsq(X, y, rcond=None)[0]
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def calibrate(cal: pd.DataFrame, ev: pd.DataFrame, m: str, w=None) -> dict:
    y = cal.human.to_numpy(float)
    b = ols(cal[[m]].to_numpy(float), y, w)
    lin = b[0] + b[1] * ev[m].to_numpy(float)
    b2 = ols(cal[[m, "words"]].to_numpy(float), y, w)
    lin_len = b2[0] + b2[1] * ev[m].to_numpy(float) + b2[2] * ev.words.to_numpy(float)
    ww = np.ones(len(cal)) if w is None else w
    lev = pd.Series(y * ww).groupby(cal[m].to_numpy()).sum() / pd.Series(ww).groupby(cal[m].to_numpy()).sum()
    mp = np.array([lev.get(v, b[0] + b[1] * v) for v in ev[m].to_numpy()])
    b3 = ols(cal[["words"]].to_numpy(float), y, w)
    ln = b3[0] + b3[1] * ev.words.to_numpy(float)
    h = ev.human.to_numpy(int)
    return {"raw": C.qwk(h, ev[m].astype(int)), "lin": C.qwk(h, to_score(lin)), "lin_len": C.qwk(h, to_score(lin_len)),
            "map": C.qwk(h, to_score(mp)), "len": C.qwk(h, to_score(ln))}


# ---- D1: 500 / 1,503 random splits of the test set ----
NSPLIT, NCAL = 200, 500
rng = np.random.default_rng(C.SEED)
res = {m: [] for m in ["qwen9b", "gemma"]}
deb = {"deberta": [], "deberta_n500": []}
for _ in range(NSPLIT):
    perm = rng.permutation(len(T))
    cal, ev = T.iloc[perm[:NCAL]], T.iloc[perm[NCAL:]]
    for m in res:
        res[m].append(calibrate(cal.dropna(subset=[m]), ev.dropna(subset=[m]), m))
    for m in deb:
        deb[m].append(C.qwk(ev.human.astype(int), ev[m].astype(int)))
out.note("")
out.note(f"D1: {NSPLIT} random splits, {NCAL} calibration / {len(T) - NCAL} evaluation essays; mean [2.5%, 97.5% of splits]")
for m, rows in res.items():
    df = pd.DataFrame(rows)
    for c in df.columns:
        out.put(f"r1.q2.d1.{m}.{c}.qwk.mean", df[c].mean())
        out.put(f"r1.q2.d1.{m}.{c}.qwk.p2_5", df[c].quantile(0.025))
        out.put(f"r1.q2.d1.{m}.{c}.qwk.p97_5", df[c].quantile(0.975))
    out.put(f"r1.q2.d1.{m}.lin_len_minus_len.mean", (df.lin_len - df.len).mean(), "gain of LLM + length over length alone")
for m, v in deb.items():
    out.put(f"r1.q2.d1.{m}.qwk.mean", float(np.mean(v)))
    out.put(f"r1.q2.d1.{m}.qwk.p2_5", float(np.percentile(v, 2.5)))
    out.put(f"r1.q2.d1.{m}.qwk.p97_5", float(np.percentile(v, 97.5)))

# ---- D2: fit on the 100 device-sample essays (run 1, GPU), evaluate on the whole test set ----
out.note("")
out.note("D2: fitted on the 100 device-sample essays (run 1 GPU), weights = corpus share / sample share of the human score")
files = {f.stem: f for d in C.PILOT_DIRS for f in (C.R / d).glob("*__*.csv")}
for m, stem in [("qwen9b", "qwen_qwen3.5-9b__gpu"), ("gemma", "google_gemma-4-e4b__gpu")]:
    dv = pd.read_csv(files[stem]).set_index("essay_id")
    assert not set(dv.index) & set(T.index)
    cal = pd.DataFrame({"human": dv.human, m: dv.pred.astype(float), "words": words.reindex(dv.index)})
    share = cal.human.value_counts(normalize=True)
    w = (cal.human.map(corpus_share) / cal.human.map(share)).to_numpy()
    r = calibrate(cal, T.dropna(subset=[m]), m, w)
    for c, v in r.items():
        out.put(f"r1.q2.d2.{m}.{c}.qwk", v)
out.note("")
out.note("Note: OLS calibration pulls predictions toward the mean, which lowers QWK when the input has few levels (lin, map")
out.note("below raw). Calibrators tuned for QWK (e.g. cut-points chosen to maximize QWK on the calibration essays) were not")
out.note("tried; they could do better than lin/map, so 'calibration does not help' is not supported, only 'these did not'.")
out.write()
C.register(out)
