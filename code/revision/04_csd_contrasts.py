"""Q4: all paired conditional-score-difference (CSD) contrasts between scorers, per group, with multiplicity
adjustment; a slope-adjusted version; and the CSD-on-group-mean correlation without complementary duplicates.

Request: P/state/r1_analysis_requests.md Q4 (from panel_synthesis__r1.md A7, C8; reference handling C7).
mirrors: CSD = paper/registry.py:68-70 (err = round(pred) - human, minus the mean error at the same human score,
         the reference recomputed inside every resample), paired bootstrap = registry.py:72-87 (2,000 resamples of
         the 2,002 common essays with replacement, default_rng(42), 95% percentile); group set = the 13 groups with
         n >= 30 (fairness.py:41-63; registry.py:354 groups.n30); r across groups = registry.py:321-322
         (fairness.analyse on each scorer's own scored essays).
Inputs: unrounded per-essay files (registry.py TEST), not Appendix B.

Family and adjustment. The full set is 13 groups x 3 scorer pairs = 39 contrasts. The main family is the
26 contrasts against the fine-tuned model (Qwen3.5-9B - DeBERTa, Gemma - DeBERTa), as the synthesis asks;
Qwen3.5-9B - Gemma (13 more) is reported as a second family. Two adjustments:
  Holm  : Holm step-down on two-sided bootstrap p-values, p = min(1, 2 min((#d<=0 + 1)/(B+1), (#d>=0 + 1)/(B+1)));
  band  : simultaneous 95% band (max-|t| over the family, each contrast scaled by its bootstrap SE).
Selection rule of the paper's 3 reported contrasts (ELL, Black, disability) is not recorded in the code
(registry.py:74-76 lists them by hand); this script reports all 39.
Slope-adjusted: for each scorer, OLS of the 13 group CSDs on the 13 group mean human scores (the Fig. 6 fit),
recomputed in every resample; the contrast is the difference of the two scorers' residuals from their own fit.
EXPLORATORY: the slope-adjusted contrasts and the deduplicated r (not in the paper's plan).

What each result can and cannot support (one line each):
  r1.q4.n_contrasts / n_holm_sig*  - how many of the full set of contrasts stay nonzero after adjustment;
                                     supports or retracts "the scorers part ways for group X".
  r1.q4.<pair>.<group>.*           - each paired contrast with raw CI, Holm p and simultaneous band.
  r1.q4.slopeadj.<pair>.<group>.*  - EXPLORATORY: the contrast net of each scorer's own CSD-on-mean slope; it removes
                                     a linear shared pattern, not rating error as such (see 05_kelley_sensitivity).
  r1.q4.r.<set>.<scorer>           - EXPLORATORY: r across groups with one member per complementary pair; descriptive,
                                     n = 9 or 5 points, no test.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _common as C  # noqa: E402

out = C.Out("04_csd_contrasts.txt", __doc__.split("\n")[0] + "\nSource: 04_csd_contrasts.py; B = 2000, seed 42.")
SC = ["deberta", "qwen9b", "gemma"]
PAIRS = [("qwen9b", "deberta"), ("gemma", "deberta"), ("qwen9b", "gemma")]

# ---- as coded baseline: the author's own review_checks() (registry.py:43-92), run unchanged ----
out.note("As-coded baseline rows: paper/registry.py review_checks() rerun; must equal the registered values.")
rc = C.AR.review_checks()
for g in ["ell", "black", "disability"]:
    for o in ["qwen9b", "gemma"]:
        for suf in ["", ".lo", ".hi"]:
            k = f"csddiff.{o}_minus_deberta.{g}{suf}"
            assert abs(rc[k] - C.reg_value(k)) < 1e-12, k
            out.put(f"asis.{k}", rc[k], f"registry {k} = {C.reg_value(k):.6g}")

# ---- data on the 2,002 common essays ----
d = C.load_common()
base = d["deberta"]
H = base.human.to_numpy(int)
for m in SC:
    assert (d[m].human.to_numpy(int) == H).all()
E = {m: d[m].pred.round().to_numpy(float) - H for m in SC}
masks = np.array([(base[col] == val).to_numpy() for col, val, _ in C.GROUP13])
names = [n for _, _, n in C.GROUP13]
n_g = masks.sum(1)


def csd_all(idx: np.ndarray):
    """CSD (13 groups x 3 scorers) and group mean human scores on the essays idx (reference recomputed)."""
    h = H[idx]
    mk = masks[:, idx].astype(float)
    cnt = mk.sum(1)
    res = {}
    for m in SC:
        e = E[m][idx]
        ref = np.bincount(h - 1, e, minlength=6) / np.maximum(np.bincount(h - 1, minlength=6), 1)
        res[m] = mk @ (e - ref[h - 1]) / cnt
    return res, mk @ h / cnt


def slope_resid(csd: np.ndarray, mh: np.ndarray):
    b, a = np.polyfit(mh, csd, 1)
    return csd - (a + b * mh), b


idx0 = np.arange(len(H))
est, mh0 = csd_all(idx0)
# my numpy CSD reproduces the registered point estimates of the 3 reported contrasts
for g, gname in [("ell", "ell"), ("black", "black"), ("disability", "disability")]:
    j = names.index(gname)
    for o in ["qwen9b", "gemma"]:
        k = f"csddiff.{o}_minus_deberta.{g}"
        assert abs(est[o][j] - est["deberta"][j] - C.reg_value(k)) < 1e-12, k

rng = np.random.default_rng(C.SEED)
boot = {m: np.empty((C.B, 13)) for m in SC}
bmh = np.empty((C.B, 13))
for b in range(C.B):
    bi = rng.choice(idx0, len(idx0), replace=True)
    r_, m_ = csd_all(bi)
    for m in SC:
        boot[m][b] = r_[m]
    bmh[b] = m_


def pval(dist: np.ndarray) -> float:
    lo = ((dist <= 0).sum() + 1) / (C.B + 1)
    hi = ((dist >= 0).sum() + 1) / (C.B + 1)
    return min(1.0, 2 * min(lo, hi))


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def family(rows: list[dict], tag: str) -> None:
    """Holm and a simultaneous max-|t| band over the rows of one family."""
    D = np.column_stack([r["dist"] for r in rows])
    e = np.array([r["est"] for r in rows])
    se = D.std(0, ddof=1)
    crit = np.percentile(np.abs((D - e) / se).max(1), 95)
    padj = holm(np.array([r["p"] for r in rows]))
    for r, pa, s in zip(rows, padj, se):
        r[f"p_holm_{tag}"], r[f"band_lo_{tag}"], r[f"band_hi_{tag}"] = pa, r["est"] - crit * s, r["est"] + crit * s
    rows[0][f"crit_{tag}"] = crit


def contrasts(kind: str) -> list[dict]:
    rows = []
    if kind == "slopeadj":
        res0 = {m: slope_resid(est[m], mh0)[0] for m in SC}
        resb = {m: np.array([slope_resid(boot[m][b], bmh[b])[0] for b in range(C.B)]) for m in SC}
    else:
        res0, resb = est, boot
    for a, b in PAIRS:
        for j, g in enumerate(names):
            dist = resb[a][:, j] - resb[b][:, j]
            rows.append({"pair": f"{a}_minus_{b}", "group": g, "n": int(n_g[j]), "est": res0[a][j] - res0[b][j],
                         "lo": np.percentile(dist, 2.5), "hi": np.percentile(dist, 97.5), "dist": dist, "p": pval(dist)})
    fam26 = [r for r in rows if r["pair"].endswith("_minus_deberta")]
    family(fam26, "26")
    family(rows, "39")
    return rows


def report(rows: list[dict], prefix: str, title: str) -> None:
    out.note("")
    out.note(title)
    out.note("pair | group | n | est [95% percentile] | p raw | Holm p (26) | band (26) | Holm p (39) | band (39)")
    for r in rows:
        f26 = "p_holm_26" in r
        out.note(f"{r['pair']} | {r['group']} | {r['n']} | {r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p']:.4f} | "
                 + (f"{r['p_holm_26']:.4f} | [{r['band_lo_26']:+.3f}, {r['band_hi_26']:+.3f}]" if f26 else "- | -")
                 + f" | {r['p_holm_39']:.4f} | [{r['band_lo_39']:+.3f}, {r['band_hi_39']:+.3f}]")
    for r in rows:
        k = f"{prefix}.{r['pair']}.{r['group']}"
        out.put(k, r["est"]); out.put(k + ".lo", r["lo"]); out.put(k + ".hi", r["hi"]); out.put(k + ".p", r["p"])
        if "p_holm_26" in r:
            out.put(k + ".p_holm26", r["p_holm_26"]); out.put(k + ".band26.lo", r["band_lo_26"]); out.put(k + ".band26.hi", r["band_hi_26"])
        out.put(k + ".p_holm39", r["p_holm_39"])
    f26 = [r for r in rows if "p_holm_26" in r]
    out.put(f"{prefix}.n_raw_sig26", sum(1 for r in f26 if r["lo"] > 0 or r["hi"] < 0), "of 26: raw 95% interval excludes 0")
    out.put(f"{prefix}.n_holm_sig26", sum(1 for r in f26 if r["p_holm_26"] < 0.05), "of 26: Holm-adjusted p < 0.05")
    out.put(f"{prefix}.n_band_sig26", sum(1 for r in f26 if r["band_lo_26"] > 0 or r["band_hi_26"] < 0), "of 26: simultaneous band excludes 0")
    out.put(f"{prefix}.n_raw_sig39", sum(1 for r in rows if r["lo"] > 0 or r["hi"] < 0), "of 39")
    out.put(f"{prefix}.n_holm_sig39", sum(1 for r in rows if r["p_holm_39"] < 0.05), "of 39: Holm p < 0.05")
    out.put(f"{prefix}.band26.crit", f26[0]["crit_26"], "max-|t| critical value, family of 26")


out.put("r1.q4.n_contrasts", 39, "13 groups x 3 scorer pairs")
out.put("r1.q4.n_contrasts_vs_deberta", 26, "13 groups x 2 pairs against the fine-tuned model")
report(contrasts("raw"), "r1.q4", "Paired CSD contrasts (a - b), all 39; main family = the 26 against DeBERTa")

# ---- slopes of CSD on group mean (Fig. 6 fit, common essays) with intervals ----
out.note("")
out.note("Slope of CSD on group mean human score (13 groups, common essays) and its bootstrap interval:")
sl = {m: np.array([slope_resid(boot[m][b], bmh[b])[1] for b in range(C.B)]) for m in SC}
for m in SC:
    s0 = slope_resid(est[m], mh0)[1]
    out.put(f"r1.q4.slope.{m}", s0); out.put(f"r1.q4.slope.{m}.lo", np.percentile(sl[m], 2.5)); out.put(f"r1.q4.slope.{m}.hi", np.percentile(sl[m], 97.5))
for a, b in PAIRS:
    dd = sl[a] - sl[b]
    out.put(f"r1.q4.slope.{a}_minus_{b}", slope_resid(est[a], mh0)[1] - slope_resid(est[b], mh0)[1])
    out.put(f"r1.q4.slope.{a}_minus_{b}.lo", np.percentile(dd, 2.5)); out.put(f"r1.q4.slope.{a}_minus_{b}.hi", np.percentile(dd, 97.5))
report(contrasts("slopeadj"), "r1.q4.slopeadj",
       "EXPLORATORY: slope-adjusted contrasts (difference of residuals from each scorer's own CSD-on-mean fit)")

# ---- r across groups, as coded (13) and without complementary duplication ----
out.note("")
out.note("r between group mean human score and CSD, each scorer on its own scored essays (fairness.analyse, as Fig. 6).")
out.note("Sets: all13 = as coded; focal9 = 5 race groups + ELL yes, female, econ. disadvantaged, disability;")
out.note("other9 = 5 race groups + ELL no, male, not disadvantaged, no disability; race5 = race groups only. EXPLORATORY.")
sets = {"all13": names,
        "focal9": ["asian", "black", "hispanic", "two_or_more", "white", "ell", "female", "econ", "disability"],
        "other9": ["asian", "black", "hispanic", "two_or_more", "white", "not_ell", "male", "not_econ", "not_disability"],
        "race5": ["asian", "black", "hispanic", "two_or_more", "white"]}
for m in SC:
    t = C.analyse(C.load_test(m), 30, C.B, C.SEED)
    t = t[t.n >= 30]
    lookup = {(g, v): (mh, cb) for g, v, mh, cb in zip(t.group, t.value, t.mean_human, t.cond_bias)}
    pts = {n: lookup[(col, val)] for col, val, n in C.GROUP13}
    assert len(t) == 13
    for sname, members in sets.items():
        x = np.array([pts[n][0] for n in members]); y = np.array([pts[n][1] for n in members])
        r = float(np.corrcoef(x, y)[0, 1])
        if sname == "all13":
            assert abs(r - C.reg_value(f"corr.mean_cb.{m}")) < 1e-12
            out.put(f"asis.corr.mean_cb.{m}", r, f"registry corr.mean_cb.{m} = {C.reg_value(f'corr.mean_cb.{m}'):.6g}")
        else:
            out.put(f"r1.q4.r.{sname}.{m}", r, f"n = {len(members)} groups; EXPLORATORY")
    # bootstrap interval of r (common essays), all13 and focal9
    for sname in ["all13", "focal9"]:
        j = [names.index(n) for n in sets[sname]]
        rb = np.array([np.corrcoef(bmh[b, j], boot[m][b, j])[0, 1] for b in range(C.B)])
        r0 = float(np.corrcoef(mh0[j], est[m][j])[0, 1])
        out.put(f"r1.q4.r.{sname}.{m}.common", r0, "2,002 common essays")
        out.put(f"r1.q4.r.{sname}.{m}.common.lo", np.percentile(rb, 2.5))
        out.put(f"r1.q4.r.{sname}.{m}.common.hi", np.percentile(rb, 97.5))

out.note("")
out.note("Reference handling (C7): in the paired bootstrap (registry.py:78-83 and here) the reference, i.e. the mean")
out.note("error at each human score, is recomputed on every resample. In the per-group intervals of Table V and")
out.note("Appendix B (fairness.py:38,46-49) it is computed once on the full sample and only the group's own essays are")
out.note("resampled, so those intervals ignore the reference's sampling variation.")
out.write()
pd.DataFrame([{k: v for k, v in r.items() if k != "dist"} for r in contrasts("raw")]).to_csv(C.OUT / "04_csd_contrasts_table.csv", index=False)
print(f"written: {C.OUT / '04_csd_contrasts_table.csv'}")
C.register(out)
