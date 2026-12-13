"""Q7: within-group QWK reweighted to a common score mix, with bootstrap intervals for each group, for the spread
across groups and for the scorer difference in spread.

Request: P/state/r1_analysis_requests.md Q7 (from panel_synthesis__r1.md B6).
mirrors: within-group QWK = pilot/fairness.py:50 (qwk of human vs rounded pred within the group), group set = the
         13 groups with n >= 30 and spread = max - min over them (paper/registry.py:319-320, fair.<m>.max_qwk_gap);
         bootstrap settings = 2,000 resamples, default_rng(42), percentile (fairness.py:33,47; registry.py:78-87).
Reweighting: each essay of group g at human score s gets weight p_test(s) / p_g(s), where p_test is the score
marginal of the scorer's whole test set; weighted QWK uses weighted confusion counts (cohen_kappa_score with
sample_weight gives the same value). This is the "common score mix" idea of Table II's matched-mix column done by
weighting instead of subsampling. A score level absent from a group cannot be restored; the remaining weights are
renormalized (reported as n_missing_levels).
Point estimates: each scorer on its own scored essays (as Table V). Intervals: the 2,002 common essays resampled as
a whole (paired across scorers and groups), so the spread and the scorer difference in spread have joint intervals.
Exploratory: the reweighted values are not in the paper's plan.

What each result can and cannot support (one line each):
  r1.q7.<m>.<group>.qwk_rw      - group agreement with the score mix held fixed; if the low groups stay low, the
                                  ordering is not only a score-level effect; it cannot say why the scorer is worse there.
  r1.q7.<m>.spread_rw (+lo/hi)  - spread of agreement across groups on a common mix, with sampling interval.
  r1.q7.spread_rw.diff.*        - whether the prompted models' wider spread survives essay resampling.
  r1.q7.<m>.p_focal3_lowest     - share of resamples where ELL, disability and Black students are the 3 lowest groups.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import re  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

import _common as C  # noqa: E402

out = C.Out("07_group_qwk_reweighted.txt", __doc__.split("\n")[0] + "\nSource: 07_group_qwk_reweighted.py; EXPLORATORY (reweighted values).")
SC = ["deberta", "qwen9b", "gemma"]
names = [n for _, _, n in C.GROUP13]
FOCAL = {"ell", "disability", "black"}


def wqwk(h, p, w):
    cm = np.bincount((h - 1) * 6 + (p - 1), weights=w, minlength=36).reshape(6, 6)
    i = np.arange(6)
    W = (i[:, None] - i[None, :]) ** 2
    exp = np.outer(cm.sum(1), cm.sum(0)) / cm.sum()
    return 1 - (W * cm).sum() / (W * exp).sum()


def weights(h_g: np.ndarray, target: np.ndarray) -> np.ndarray:
    cnt = np.bincount(h_g - 1, minlength=6).astype(float)
    pg = cnt / cnt.sum()
    t = np.where(cnt > 0, target, 0.0)
    t = t / t.sum()
    ratio = np.divide(t, pg, out=np.zeros(6), where=pg > 0)
    return ratio[h_g - 1]


def group_table(df, target):
    res = {}
    for col, val, n in C.GROUP13:
        k = (df[col] == val).to_numpy()
        h, p = df.human.to_numpy(int)[k], df.pred.round().to_numpy(int)[k]
        w = weights(h, target)
        res[n] = (C.qwk(h, p), wqwk(h, p, w), int(k.sum()), int((np.bincount(h - 1, minlength=6) == 0).sum()))
    return res


point = {}
for m in SC:
    df = C.load_test(m)
    target = np.bincount(df.human.to_numpy(int) - 1, minlength=6) / len(df)
    tab = group_table(df, target)
    # as coded: unweighted group QWK and spread reproduce the registry
    for col, val, n in C.GROUP13:

        v = re.sub(r"[^a-z]+", "_", str(val).lower()).strip("_")
        assert abs(tab[n][0] - C.reg_value(f"fair.{m}.{col}.{v}.qwk")) < 1e-12, (m, n)
    sp = max(t[0] for t in tab.values()) - min(t[0] for t in tab.values())
    assert abs(sp - C.reg_value(f"fair.{m}.max_qwk_gap")) < 1e-12
    out.put(f"asis.fair.{m}.max_qwk_gap", sp, f"registry fair.{m}.max_qwk_gap = {C.reg_value(f'fair.{m}.max_qwk_gap'):.6g}")
    # check the weighted kappa against sklearn's sample_weight implementation on one group
    k = (df.ell_status == "Yes").to_numpy()
    hh, pp = df.human.to_numpy(int)[k], df.pred.round().to_numpy(int)[k]
    ww = weights(hh, target)
    assert abs(wqwk(hh, pp, ww) - cohen_kappa_score(hh, pp, weights="quadratic", sample_weight=ww)) < 1e-12
    point[m] = tab

# ---- bootstrap on the common essays, whole-sample resampling, paired across scorers ----
d = C.load_common()
H = d["deberta"].human.to_numpy(int)
Pm = {m: d[m].pred.round().to_numpy(int) for m in SC}
masks = np.array([(d["deberta"][col] == val).to_numpy() for col, val, _ in C.GROUP13])
rng = np.random.default_rng(C.SEED)
bq = {m: np.empty((C.B, 13)) for m in SC}
bqu = {m: np.empty((C.B, 13)) for m in SC}
idx0 = np.arange(len(H))
for b in range(C.B):
    bi = rng.choice(idx0, len(idx0), replace=True)
    h = H[bi]
    target = np.bincount(h - 1, minlength=6) / len(h)
    for j in range(13):
        sel = bi[masks[j, bi]]
        hg = H[sel]
        w = weights(hg, target)
        for m in SC:
            bq[m][b, j] = wqwk(hg, Pm[m][sel], w)
            bqu[m][b, j] = wqwk(hg, Pm[m][sel], np.ones(len(sel)))

for m in SC:
    tab = point[m]
    out.note("")
    out.note(f"{m}: group | n | QWK (as coded) | QWK reweighted [95%] | score levels absent")
    for j, n in enumerate(names):
        q, qr, nn, miss = tab[n]
        lo, hi = np.percentile(bq[m][:, j], [2.5, 97.5])
        out.note(f"  {n} | {nn} | {q:.3f} | {qr:.3f} [{lo:.3f}, {hi:.3f}] | {miss}")
        out.put(f"r1.q7.{m}.{n}.qwk", q)
        out.put(f"r1.q7.{m}.{n}.qwk_rw", qr)
        out.put(f"r1.q7.{m}.{n}.qwk_rw.lo", lo)
        out.put(f"r1.q7.{m}.{n}.qwk_rw.hi", hi)
        out.put(f"r1.q7.{m}.{n}.n_missing_levels", miss)
    rw = np.array([tab[n][1] for n in names]); uw = np.array([tab[n][0] for n in names])
    out.put(f"r1.q7.{m}.spread", uw.max() - uw.min(), "as coded, own essays")
    s_b = bqu[m].max(1) - bqu[m].min(1)
    out.put(f"r1.q7.{m}.spread.lo", np.percentile(s_b, 2.5)); out.put(f"r1.q7.{m}.spread.hi", np.percentile(s_b, 97.5))
    out.put(f"r1.q7.{m}.spread_rw", rw.max() - rw.min())
    s_b = bq[m].max(1) - bq[m].min(1)
    out.put(f"r1.q7.{m}.spread_rw.lo", np.percentile(s_b, 2.5)); out.put(f"r1.q7.{m}.spread_rw.hi", np.percentile(s_b, 97.5))
    low3 = [names[j] for j in np.argsort(rw)[:3]]
    out.note(f"  lowest three groups, reweighted: {', '.join(low3)}; unweighted: {', '.join(names[j] for j in np.argsort(uw)[:3])}")
    out.put(f"r1.q7.{m}.focal3_lowest_rw", int(set(low3) == FOCAL), "1 = ELL, disability, Black are the 3 lowest after reweighting")
    out.put(f"r1.q7.{m}.p_focal3_lowest", float(np.mean([set(np.array(names)[np.argsort(r)[:3]]) == FOCAL for r in bq[m]])),
            "share of resamples, reweighted")
    out.put(f"r1.q7.{m}.min_rw", rw.min()); out.put(f"r1.q7.{m}.max_rw", rw.max())

out.note("")
out.note("Scorer difference in spread (paired, common essays):")
for a in ["qwen9b", "gemma"]:
    for tag, arr in [("spread_rw", bq), ("spread", bqu)]:
        dd = (arr[a].max(1) - arr[a].min(1)) - (arr["deberta"].max(1) - arr["deberta"].min(1))
        if tag == "spread_rw":
            est = (max(point[a][n][1] for n in names) - min(point[a][n][1] for n in names)) - \
                  (max(point["deberta"][n][1] for n in names) - min(point["deberta"][n][1] for n in names))
        else:
            est = (max(point[a][n][0] for n in names) - min(point[a][n][0] for n in names)) - \
                  (max(point["deberta"][n][0] for n in names) - min(point["deberta"][n][0] for n in names))
        k = f"r1.q7.{tag}.diff.{a}_minus_deberta"
        out.put(k, est); out.put(k + ".lo", np.percentile(dd, 2.5)); out.put(k + ".hi", np.percentile(dd, 97.5))
out.note("")
out.note("Caveat: the max - min spread is biased upward in resamples (a max of noisy values); its interval describes")
out.note("sampling variation of the statistic, not a test of zero spread.")
out.write()
C.register(out)
