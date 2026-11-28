"""Side-by-side fairness of several scorers on the same essays (output of fairness.py per model).

Usage: python compare_fairness.py out.md name1=per_essay1.csv name2=per_essay2.csv ...
Writes a combined markdown with SMD, conditional bias and QWK per subgroup for every model,
and the same three numbers for the whole set.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).parent))
from fairness import analyse  # noqa: E402


def main(out: str, pairs: list[str]) -> None:
    tabs, overall = [], []
    for p in pairs:
        name, f = p.split("=", 1)
        df = pd.read_csv(f).dropna(subset=["pred"]).reset_index(drop=True)
        df["pred"] = df["pred"].astype(float)
        t = analyse(df, 30, 2000, 42)
        t["model"] = name
        tabs.append(t)
        overall.append({"model": name, "n": len(df),
                        "qwk": cohen_kappa_score(df.human, df.pred.round().astype(int), weights="quadratic"),
                        "smd": (df.pred.mean() - df.human.mean()) / df.human.std(ddof=1),
                        "exact": (df.pred.round() == df.human).mean()})
    t = pd.concat(tabs)
    cell = lambda r: f"{r.cond_bias:+.2f}{'*' if (r.cb_lo > 0 or r.cb_hi < 0) and r.n >= 30 else ''}"
    t["cb"] = t.apply(cell, axis=1)
    t["smd_s"] = t.smd.map(lambda v: f"{v:+.2f}")
    t["qwk_s"] = t.qwk.map(lambda v: f"{v:.2f}")
    names = [p.split("=", 1)[0] for p in pairs]
    lines = ["# Fairness comparison on the same essays\n", "## Overall\n",
             "| model | n | QWK | exact | SMD |", "|---|---|---|---|---|"]
    lines += [f"| {o['model']} | {o['n']} | {o['qwk']:.3f} | {o['exact']:.2f} | {o['smd']:+.3f} |" for o in overall]
    for metric, col, note in [("Conditional bias (points; * = 95% CI excludes 0)", "cb", ""),
                              ("SMD (flag |SMD| > 0.10)", "smd_s", ""), ("QWK within subgroup", "qwk_s", "")]:
        lines += ["", f"## {metric}\n", "| group | value | n | " + " | ".join(names) + " |",
                  "|---|---|---|" + "---|" * len(names)]
        base = t[t.model == names[0]]
        for _, r in base.iterrows():
            vals = [t[(t.model == m) & (t.group == r.group) & (t.value == r.value)][col].iloc[0] for m in names]
            lines.append(f"| {r.group} | {r.value} | {r.n} | " + " | ".join(vals) + " |")
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    t.drop(columns=["cb", "smd_s", "qwk_s"]).to_csv(Path(out).with_suffix(".csv"), index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
