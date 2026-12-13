"""Q5: reliability-bounded sensitivity check of the rating-error (Kelley) reading of the CSD pattern.  EXPLORATORY.

Request: P/state/r1_analysis_requests.md Q5 (from panel_synthesis__r1.md A6).
mirrors: CSD = paper/registry.py:68-70 (err = round(pred) - human minus the mean error at the same human score),
         on the 2,002 common essays (registry.py:49-51); groups = the 13 groups with n >= 30; the Fig. 6 fit is the
         OLS of the 13 CSDs on the 13 group mean human scores (as 04_csd_contrasts.py).
Not in the paper's plan, so the whole output is exploratory.

Model (classical test theory). Human score H = T + e, e independent of T and of group, error variance
s2e = (1 - rho) var(H) with rho the reliability of the released (adjudicated) score. A scorer free of group bias
that tracks the true score with slope beta (M = a + beta T + independent error) has, given H and group g,
E[M | H, g] = a + beta E[T | H, g], and Kelley's formula with group-specific means gives
E[T | H, g] = mu_g + rho_g (H - mu_g),  rho_g = 1 - s2e / var(H | g)  (within-group reliability, lower than rho).
beta is estimated as (OLS slope of M on H) / rho, since that slope = beta rho under the model.
For each dimension (ELL, gender, economic, disability, race; missing values form their own group) every essay
gets T_hat = mu_g + rho_g (H - mu_g); the "artifact" scorer M* = beta T_hat is then put through exactly the CSD
computation used for the real scorers. Its CSDs are what rating error alone would produce for that scorer.
Reliability range: 0.60-0.85. The paper's figures are single-rater weighted kappas before adjudication,
0.659 (non-PERSUADE) and 0.745 (PERSUADE); two ratings plus adjudication should be more reliable than one
(Spearman-Brown for two raters gives 0.794 and 0.854), so 0.60-0.85 brackets both readings. Weighted kappa is
not a reliability coefficient; these values are assumptions, not estimates.

What each result can and cannot support (one line each):
  r1.q5.<m>.rho<r>.art_slope      - CSD-on-mean slope that rating error alone would produce at reliability r;
                                    compared with r1.q5.<m>.obs_slope it says whether rating error is large enough
                                    to account for the pattern. It cannot rule out a shared bias: both can coexist.
  r1.q5.<m>.rho<r>.share_slope    - art_slope / obs_slope; a share near or above 1 means rating error alone suffices.
  r1.q5.<m>.rho<r>.resid.<group>  - observed minus artifact CSD; what is left for group effects under that reliability.
  r1.q5.gap.<pair>.rho<r>.<group> - paired gap net of each scorer's artifact; artifacts differ between scorers only
                                    through beta, so paired gaps change little; it cannot separate scorer bias
                                    from a scorer-specific reaction to features the human raters also reacted to.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _common as C  # noqa: E402

out = C.Out("05_kelley_sensitivity.txt", __doc__.split("\n")[0] + "\nSource: 05_kelley_sensitivity.py. EXPLORATORY throughout.")
SC = ["deberta", "qwen9b", "gemma"]
RHOS = [0.60, 0.659, 0.70, 0.745, 0.80, 0.85]
FOCUS = ["ell", "black", "disability", "asian", "econ"]

d = C.load_common()
base = d["deberta"]
H = base.human.to_numpy(float)
masks = np.array([(base[col] == val).to_numpy() for col, val, _ in C.GROUP13])
names = [n for _, _, n in C.GROUP13]
cnt = masks.sum(1)
mh = masks @ H / cnt
dim_of = {n: col for col, _, n in C.GROUP13}


def csd(M: np.ndarray) -> np.ndarray:
    """CSD of the 13 groups for machine scores M (registry.py:68-70, applied to all groups at once)."""
    e = M - H
    ref = pd.Series(e).groupby(H).transform("mean").to_numpy()
    return masks @ (e - ref) / cnt


def fit(y):
    b, a = np.polyfit(mh, y, 1)
    return b, y - (a + b * mh)


obs = {m: csd(d[m].pred.round().to_numpy(float)) for m in SC}
# as coded: the 3 reported paired contrasts are reproduced by this CSD
for g in ["ell", "black", "disability"]:
    j = names.index(g)
    for o in ["qwen9b", "gemma"]:
        k = f"csddiff.{o}_minus_deberta.{g}"
        assert abs(obs[o][j] - obs["deberta"][j] - C.reg_value(k)) < 1e-12
        out.put(f"asis.{k}", obs[o][j] - obs["deberta"][j], f"registry {k} = {C.reg_value(k):.6g}")

varH = H.var(ddof=1)
ART: dict = {}
out.put("r1.q5.var_h", varH, "variance of the human score, common essays")


def kelley(rho: float, col: str) -> np.ndarray:
    s2e = (1 - rho) * varH
    g = base[col].fillna("(missing)").to_numpy()
    T = np.empty_like(H)
    for v in np.unique(g):
        k = g == v
        mu, vg = H[k].mean(), H[k].var(ddof=1)
        rg = max(0.0, 1 - s2e / vg)
        T[k] = mu + rg * (H[k] - mu)
    return T


for m in SC:
    M = d[m].pred.round().to_numpy(float)
    b_mh = np.polyfit(H, M, 1)[0]
    s_obs, res_obs = fit(obs[m])
    out.note("")
    out.note(f"Scorer {m}: OLS slope of machine on human score = {b_mh:.4f}; observed CSD-on-mean slope = {s_obs:.4f}")
    out.put(f"r1.q5.{m}.b_mh", b_mh)
    out.put(f"r1.q5.{m}.obs_slope", s_obs, "OLS of 13 CSDs on 13 group means (common essays)")
    for rho in RHOS:
        beta = b_mh / rho
        art = np.empty(13)
        for col in dict.fromkeys(dim_of.values()):
            T = kelley(rho, col)
            a_all = csd(beta * T)
            for j, n in enumerate(names):
                if dim_of[n] == col:
                    art[j] = a_all[j]
        s_art = np.polyfit(mh, art, 1)[0]
        resid = obs[m] - art
        tag = f"r1.q5.{m}.rho{rho:g}"
        out.put(f"{tag}.beta", beta)
        out.put(f"{tag}.art_slope", s_art, "slope rating error alone would produce")
        out.put(f"{tag}.share_slope", s_art / s_obs)
        out.put(f"{tag}.r_art_obs", float(np.corrcoef(art, obs[m])[0, 1]), "r between artifact and observed CSDs")
        out.put(f"{tag}.resid_slope", np.polyfit(mh, resid, 1)[0])
        out.put(f"{tag}.resid_r", float(np.corrcoef(mh, resid)[0, 1]), "r of residual CSD with group mean")
        for g in FOCUS:
            j = names.index(g)
            out.put(f"{tag}.art.{g}", art[j])
            out.put(f"{tag}.resid.{g}", resid[j])
        ART[(m, rho)] = art

out.note("")
out.note("Paired gaps net of each scorer's own artifact (observed gap - artifact gap):")
for o in ["qwen9b", "gemma"]:
    for rho in RHOS:
        for g in ["ell", "black", "disability"]:
            j = names.index(g)
            ag = ART[(o, rho)][j] - ART[("deberta", rho)][j]
            out.put(f"r1.q5.gap.{o}_minus_deberta.rho{rho:g}.{g}", (obs[o][j] - obs["deberta"][j]) - ag,
                    f"observed {obs[o][j] - obs['deberta'][j]:+.4f}, artifact gap {ag:+.4f}")

out.note("")
out.note("Limits: H is discrete (1-6) and bounded, so the linear Kelley formula is an approximation; the model assumes")
out.note("rating error independent of group and of the true score; beta assumes scorer error independent of rating")
out.note("error. A bias shared by all scorers (e.g. features human raters reward that correlate with group) would add")
out.note("to the artifact and cannot be separated from it with one released score.")
out.write()
C.register(out)
