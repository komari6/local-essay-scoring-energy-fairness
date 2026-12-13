"""Q1: essay-length baseline on the 2,003-essay held-out test set.

Request: P/state/r1_analysis_requests.md Q1 (from panel_synthesis__r1.md A5).
mirrors: word count = full_text.str.split().str.len()  (paper/registry.py:244, data.mean_words);
         splits = results/deberta-20261125-141412/split_{train,test}_ids.csv (train_deberta.py:97-115, saved at :183-184);
         500-essay subset = results/deberta-lc-n500/split_train_ids.csv (run_extra.py:28-38);
         rounding/clipping = train_deberta.py:82-83 (to_score); QWK = registry.py:36-37; SMD = registry.py:311.
Planned in the request (not exploratory): rows len.lin.* (main) and len.lin_prompt.*, len.ord.*.
Exploratory (marked in the output): per-prompt QWK and the length-controlled partial rank correlations.

Scorers fitted on the training split only (21,625 essays; also the 500-essay subset), never on test essays.
  lin        : OLS  score ~ words, prediction rounded and clipped to 1-6           (main row)
  lin_prompt : OLS  score ~ prompt + words x prompt (one intercept and slope per prompt)
  ord        : cumulative-logit (proportional odds) model on standardized words; predicted score = most
               probable category (fitted by maximum likelihood with scipy; statsmodels is not installed)

What each result can and cannot support (one line each):
  r1.q1.len.lin.qwk      - QWK of a word-count-only scorer; supports "length alone reaches X", i.e. a floor any
                           scorer should beat; it cannot say what the LLMs or DeBERTa use, only how far above length they are.
  r1.q1.len.lin_prompt.qwk - same with per-prompt intercepts/slopes; the stronger length baseline.
  r1.q1.len.ord.qwk      - ordinal variant; shows the result does not hinge on linear regression.
  r1.q1.len.*.n500.qwk   - the same baselines fitted on 500 essays (the label budget of the 500-essay DeBERTa).
  r1.q1.partial.*        - EXPLORATORY: rank correlation with the human score net of length; descriptive only,
                           it does not identify what a scorer attends to.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import expit  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import _common as C  # noqa: E402

out = C.Out("01_length_baseline.txt", __doc__.split("\n")[0] + "\nSource: 01_length_baseline.py; values unrounded (6 significant digits).")

full = pd.read_csv(C.DATA, usecols=["essay_id", "score", "full_text", "prompt_name"])
full["words"] = full.full_text.str.split().str.len()
train_ids = set(pd.read_csv(C.DEB / "split_train_ids.csv").essay_id)
test_ids = pd.read_csv(C.DEB / "split_test_ids.csv").essay_id
n500_ids = set(pd.read_csv(C.R / "deberta-lc-n500" / "split_train_ids.csv").essay_id)
assert len(train_ids) == 21625 and len(test_ids) == 2003 and len(n500_ids) == 500 and n500_ids <= train_ids
assert not train_ids & set(test_ids)
train = full[full.essay_id.isin(train_ids)].reset_index(drop=True)
test = full.set_index("essay_id").loc[test_ids].reset_index()
deb = C.load_test("deberta")
assert list(deb.essay_id) == list(test.essay_id) and (deb.human.to_numpy() == test.score.to_numpy()).all()

# ---- as coded baseline rows (must reproduce registered values) ----
out.note("As-coded baseline rows (reproduce registered values):")
out.put("asis.data.mean_words", full.words.mean(), f"registry data.mean_words = {C.reg_value('data.mean_words'):.6g}")
out.put("asis.test.deberta.qwk", C.qwk(deb.human, deb.pred.round().astype(int)), f"registry test.deberta.qwk = {C.reg_value('test.deberta.qwk'):.6g}")
out.put("asis.split.train", len(train), f"registry split.train = {C.reg_value('split.train'):.0f}")
assert abs(full.words.mean() - C.reg_value("data.mean_words")) < 1e-9


def to_score(x):  # train_deberta.py:82-83
    return np.clip(np.rint(x), 1, 6).astype(int)


def fit_lin(tr: pd.DataFrame, by_prompt: bool):
    if not by_prompt:
        X = np.c_[np.ones(len(tr)), tr.words]
        beta = np.linalg.lstsq(X, tr.score.to_numpy(float), rcond=None)[0]
        return lambda df: beta[0] + beta[1] * df.words.to_numpy(float), {"intercept": beta[0], "slope": beta[1]}
    coefs = {}
    for p, g in tr.groupby("prompt_name"):
        X = np.c_[np.ones(len(g)), g.words]
        coefs[p] = np.linalg.lstsq(X, g.score.to_numpy(float), rcond=None)[0]
    return lambda df: np.array([coefs[p][0] + coefs[p][1] * w for p, w in zip(df.prompt_name, df.words)]), coefs


def fit_ord(tr: pd.DataFrame):
    mu, sd = tr.words.mean(), tr.words.std()
    x, y = ((tr.words - mu) / sd).to_numpy(), tr.score.to_numpy(int)

    def cuts(th):  # increasing cut-points from an unconstrained vector
        return np.cumsum(np.r_[th[0], np.exp(th[1:])])

    def nll(par):
        b, c = par[0], cuts(par[1:])
        cdf = np.c_[np.zeros(len(x)), expit(c[None, :] - b * x[:, None]), np.ones(len(x))]
        p = cdf[np.arange(len(x)), y] - cdf[np.arange(len(x)), y - 1]
        return -np.log(np.clip(p, 1e-12, None)).sum()

    par0 = np.r_[1.0, -2.5, np.zeros(4)]
    res = minimize(nll, par0, method="BFGS")
    assert res.success or res.status == 2, res.message
    b, c = res.x[0], cuts(res.x[1:])

    def pred(df):
        z = ((df.words - mu) / sd).to_numpy()
        cdf = np.c_[np.zeros(len(z)), expit(c[None, :] - b * z[:, None]), np.ones(len(z))]
        probs = np.diff(cdf, axis=1)
        return probs.argmax(1) + 1.0, (probs * np.arange(1, 7)).sum(1)
    return pred, {"beta_per_sd": b, "cuts": c}


def metrics(prefix: str, h: np.ndarray, cont: np.ndarray, score: np.ndarray) -> None:
    out.put(f"{prefix}.qwk", C.qwk(h, score))
    out.put(f"{prefix}.exact", float((score == h).mean()))
    out.put(f"{prefix}.adjacent", float((np.abs(score - h) <= 1).mean()), "within one point")
    out.put(f"{prefix}.spearman_cont", float(spearmanr(h, cont).statistic), "continuous prediction")
    out.put(f"{prefix}.spearman_rounded", float(spearmanr(h, score).statistic), "rounded 1-6 score")
    out.put(f"{prefix}.smd", float((score.mean() - h.mean()) / h.std(ddof=1)), "rounded score, as registry.py:311")


h = test.score.to_numpy(int)
preds = pd.DataFrame({"essay_id": test.essay_id, "prompt_name": test.prompt_name, "human": h, "words": test.words})
out.note("")
out.note("Length-only scorers on the 2,003 test essays (fitted on the training split only):")
for tag, tr in [("", train), (".n500", train[train.essay_id.isin(n500_ids)])]:
    f, co = fit_lin(tr, False)
    cont = f(test); sc = to_score(cont)
    out.note(f"lin{tag}: score = {co['intercept']:.4f} + {co['slope']:.6f} x words  (fitted on n = {len(tr)})")
    metrics(f"r1.q1.len.lin{tag}", h, cont, sc)
    preds[f"lin{tag}"], preds[f"lin{tag}_cont"] = sc, cont
    f, co = fit_lin(tr, True)
    cont = f(test); sc = to_score(cont)
    metrics(f"r1.q1.len.lin_prompt{tag}", h, cont, sc)
    preds[f"lin_prompt{tag}"] = sc
    f, co = fit_ord(tr)
    sc, ev = f(test)
    out.note(f"ord{tag}: beta per SD of words = {co['beta_per_sd']:.4f}; cut-points {np.round(co['cuts'], 3).tolist()}")
    metrics(f"r1.q1.len.ord{tag}", h, ev, sc.astype(int))
    preds[f"ord{tag}"] = sc.astype(int)

out.note("")
out.note("Reference on the same essays (registered values): DeBERTa 0.795, Qwen3.5-9B 0.609, Gemma-4-E4B 0.467 (n = 2,002).")
out.put("r1.q1.words.test.mean", test.words.mean())
out.put("r1.q1.words.train.mean", train.words.mean())

# ---- EXPLORATORY: per-prompt QWK of every scorer and of the length baseline ----
out.note("")
out.note("EXPLORATORY: per-prompt QWK (test set) of the length baselines and the three scorers")
sc = {m: C.load_test(m).set_index("essay_id").pred.round() for m in ["deberta", "qwen9b", "gemma"]}
pp = preds.set_index("essay_id")
rows = []
for p, g in pp.groupby("prompt_name"):
    r = {"prompt": p, "n": len(g), "len_lin": C.qwk(g.human, g.lin), "len_lin_prompt": C.qwk(g.human, g.lin_prompt)}
    for m, s in sc.items():
        ss = s.reindex(g.index).dropna()
        r[m] = C.qwk(g.human.loc[ss.index], ss.astype(int))
    rows.append(r)
tab = pd.DataFrame(rows)
for line in tab.to_string(index=False, float_format=lambda v: f"{v:.3f}").splitlines():
    out.note(line)
slug = lambda s: "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")  # noqa: E731
for _, r in tab.iterrows():
    out.put(f"explor.q1.prompt.{slug(r.prompt)}.len_lin.qwk", r.len_lin)
    out.put(f"explor.q1.prompt.{slug(r.prompt)}.len_lin_prompt.qwk", r.len_lin_prompt)
out.put("r1.q1.prompts_len_lin_prompt_above_qwen9b", int((tab.len_lin_prompt > tab.qwen9b).sum()),
        "EXPLORATORY: number of the 7 prompts where length-by-prompt beats Qwen3.5-9B")

# ---- EXPLORATORY: partial Spearman correlation with the human score, controlling for words ----
out.note("")
out.note("EXPLORATORY: partial rank correlation (Spearman, on ranks, residualized on rank of words) on the 2,002 common essays")
d = C.load_common()
w = test.set_index("essay_id").words.reindex(d["deberta"].index)
rk = lambda v: pd.Series(v).rank().to_numpy()  # noqa: E731


def partial(a, b, z):
    a, b, z = rk(a), rk(b), rk(z)
    ra = a - np.polyval(np.polyfit(z, a, 1), z)
    rb = b - np.polyval(np.polyfit(z, b, 1), z)
    return float(np.corrcoef(ra, rb)[0, 1])


hh = d["deberta"].human.to_numpy()
for m in ["deberta", "qwen9b", "gemma"]:
    out.put(f"r1.q1.partial.{m}", partial(hh, d[m].pred.round().to_numpy(), w.to_numpy()), "rounded score; EXPLORATORY")
out.put("r1.q1.partial.deberta_raw", partial(hh, d["deberta"].raw.to_numpy(), w.to_numpy()), "unrounded; EXPLORATORY")
out.put("r1.q1.spearman.words_human", float(spearmanr(hh, w).statistic), "common essays")

out.write()
preds.to_csv(C.OUT / "01_length_baseline_test_predictions.csv", index=False)
print(f"written: {C.OUT / '01_length_baseline_test_predictions.csv'}")
C.register(out)
