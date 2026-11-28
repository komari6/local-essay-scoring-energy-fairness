"""Subgroup fairness of automated scores (per-essay CSV with columns human, pred, raw?, group columns).

Metrics per subgroup (following Williamson, Xi & Breyer 2012 and Loukina, Madnani & Zechner 2019):
  - SMD   : standardized mean difference (mean(pred) - mean(human)) / SD(human, whole set).
            ETS practice flags |SMD| > 0.10 for a subgroup.
  - QWK   : agreement within the subgroup, and the drop from the overall QWK (flag drop > 0.10).
  - cond. bias : mean error (pred - human) after removing the overall error at the same human
            score level. Separates "this group is scored differently" from regression to the mean
            (any model over-scores weak essays and under-scores strong ones, so groups with lower
            human scores look 'over-scored' even with no group effect). In score points; also as SD units.
  - 95% bootstrap CIs (essays resampled within the subgroup) for SMD and conditional bias.
Groups with n < --min-n are reported but not flagged.

Usage: python fairness.py <per-essay.csv> [--label NAME] [--out fairness.md] [--use raw|pred]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

GROUPS = ["ell_status", "gender", "race_ethnicity", "economically_disadvantaged", "student_disability_status"]


def qwk(h, p) -> float:
    return cohen_kappa_score(h, p, weights="quadratic") if len(set(h)) > 1 else float("nan")


def analyse(df: pd.DataFrame, min_n: int, n_boot: int, seed: int, by_prompt: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sd_h = df.human.std(ddof=1)
    err = df.pred - df.human
    # overall error at each human score level (optionally each human score x prompt cell)
    keys = [df.human, df.prompt_name] if by_prompt else [df.human]
    cerr = err - err.groupby(keys).transform("mean")    # conditional (level-adjusted) error
    overall_qwk = qwk(df.human, df.pred.round().astype(int))
    rows = []
    for g in GROUPS:
        if g not in df:
            continue
        for val, sub in df.groupby(g):
            idx = sub.index.to_numpy()
            e, ce, h = err[idx].to_numpy(), cerr[idx].to_numpy(), df.human[idx].to_numpy()
            boots = rng.integers(0, len(idx), (n_boot, len(idx)))
            smd_b = e[boots].mean(1) / sd_h
            ce_b = ce[boots].mean(1)
            gq = qwk(h, df.pred[idx].round().astype(int))
            smd = e.mean() / sd_h
            r = {"group": g, "value": val, "n": len(idx), "mean_human": h.mean(),
                 "mean_pred": df.pred[idx].mean(), "smd": smd,
                 "smd_lo": np.percentile(smd_b, 2.5), "smd_hi": np.percentile(smd_b, 97.5),
                 "cond_bias": ce.mean(), "cb_lo": np.percentile(ce_b, 2.5), "cb_hi": np.percentile(ce_b, 97.5),
                 "cond_bias_sd": ce.mean() / sd_h, "mae": np.abs(e).mean(), "qwk": gq,
                 "qwk_drop": overall_qwk - gq}
            small = len(idx) < min_n
            r["flags"] = "n<{}".format(min_n) if small else ", ".join(
                f for f, c in [("SMD>0.10", abs(smd) > 0.10),
                               ("cond.bias≠0", r["cb_lo"] > 0 or r["cb_hi"] < 0),
                               ("QWK drop>0.10", r["qwk_drop"] > 0.10)] if c)
            rows.append(r)
    out = pd.DataFrame(rows)
    out.attrs["overall_qwk"] = overall_qwk
    return out


def to_md(t: pd.DataFrame, label: str, n: int) -> str:
    lines = [f"## {label}  (n = {n}, overall QWK = {t.attrs['overall_qwk']:.3f})", "",
             "| group | value | n | mean human | mean model | SMD [95% CI] | cond. bias (points) [95% CI] | MAE | QWK | flags |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        lines.append(f"| {r.group} | {r.value} | {r.n} | {r.mean_human:.2f} | {r.mean_pred:.2f} | "
                     f"{r.smd:+.3f} [{r.smd_lo:+.3f}, {r.smd_hi:+.3f}] | "
                     f"{r.cond_bias:+.3f} [{r.cb_lo:+.3f}, {r.cb_hi:+.3f}] | {r.mae:.3f} | {r.qwk:.3f} | {r['flags']} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--label", nargs="*")
    ap.add_argument("--use", default="pred", choices=["pred", "raw"],
                    help="pred = the rounded score a student would receive (default); raw = continuous output")
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--by-prompt", action="store_true", help="condition bias on human score x prompt")
    a = ap.parse_args()
    parts = []
    for i, f in enumerate(a.csv):
        df = pd.read_csv(f).dropna(subset=["pred"]).reset_index(drop=True)
        df["pred"] = df[a.use].astype(float)
        label = a.label[i] if a.label and i < len(a.label) else Path(f).stem
        t = analyse(df, a.min_n, a.boot, a.seed, a.by_prompt)
        t.insert(0, "model", label)
        t.to_csv(Path(f).with_name(f"fairness_{Path(f).stem}.csv"), index=False)
        parts.append(to_md(t, label, len(df)))
    md = "# Subgroup fairness\n\n" + "\n\n".join(parts) + "\n"
    out = Path(a.out) if a.out else Path(a.csv[0]).with_name("fairness.md")
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
