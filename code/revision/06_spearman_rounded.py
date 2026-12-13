"""Q6: Spearman's rho with DeBERTa's predictions rounded to integer scores, next to the current values.

Request: P/state/r1_analysis_requests.md Q6 (from panel_synthesis__r1.md B4).
mirrors: paper/registry.py:49-54 (common 2,002 essays; spearmanr(human, raw) for DeBERTa, spearmanr(human, pred) for
         the LLMs). Rounded DeBERTa score = the 'pred' column (train_deberta.py:82-83,120). Kendall tau-b added as the
         tie-aware alternative named in the synthesis. Paired bootstrap of the differences: 2,000 resamples of the
         common essays, default_rng(42), percentile (registry.py:47,78-87 design).

What each result can and cannot support (one line each):
  r1.q6.spearman.deberta_rounded - like-for-like rank agreement (integer vs integer); supports "ranked essays more
                                   consistently" only if it stays above the LLM values, which the difference CI tests.
  r1.q6.kendall.*                - same comparison with tau-b, which handles the many ties of integer scores.
  r1.q6.diff.*                   - paired bootstrap CI of the rounded-DeBERTa minus LLM rho; essay sampling only.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np  # noqa: E402
from scipy.stats import kendalltau, rankdata, spearmanr  # noqa: E402

import _common as C  # noqa: E402

out = C.Out("06_spearman_rounded.txt", __doc__.split("\n")[0] + "\nSource: 06_spearman_rounded.py; 2,002 common essays.")
d = C.load_common()
h = d["deberta"].human.to_numpy()
x = {"deberta_raw": d["deberta"].raw.to_numpy(), "deberta_rounded": d["deberta"].pred.round().to_numpy(),
     "qwen9b": d["qwen9b"].pred.round().to_numpy(), "gemma": d["gemma"].pred.round().to_numpy()}

out.note("As-coded baseline rows (registry spearman.*):")
for m, src in [("deberta", "deberta_raw"), ("qwen9b", "qwen9b"), ("gemma", "gemma")]:
    v = float(spearmanr(h, x[src]).statistic)
    assert abs(v - C.reg_value(f"spearman.{m}")) < 1e-12
    out.put(f"asis.spearman.{m}", v, f"registry spearman.{m} = {C.reg_value(f'spearman.{m}'):.6g}")

out.note("")
for m, v in x.items():
    out.put(f"r1.q6.spearman.{m}", float(spearmanr(h, v).statistic))
    out.put(f"r1.q6.kendall.{m}", float(kendalltau(h, v, variant="b").statistic), "tau-b")


def rho_fast(a, b):
    ra, rb = rankdata(a), rankdata(b)
    return np.corrcoef(ra, rb)[0, 1]


rng = np.random.default_rng(C.SEED)
idx = np.arange(len(h))
bs = {k: [] for k in ["deberta_rounded-qwen9b", "deberta_rounded-gemma", "deberta_raw-deberta_rounded"]}
for _ in range(C.B):
    bi = rng.choice(idx, len(idx), replace=True)
    r = {m: rho_fast(h[bi], v[bi]) for m, v in x.items()}
    for k in bs:
        a, b = k.split("-")
        bs[k].append(r[a] - r[b])
out.note("")
out.note("Paired bootstrap differences in Spearman rho (2,000 resamples, seed 42):")
for k, v in bs.items():
    a, b = k.split("-")
    est = float(spearmanr(h, x[a]).statistic - spearmanr(h, x[b]).statistic)
    key = f"r1.q6.diff.{a}_minus_{b}"
    out.put(key, est); out.put(key + ".lo", np.percentile(v, 2.5)); out.put(key + ".hi", np.percentile(v, 97.5))
out.write()
C.register(out)
