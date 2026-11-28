"""Summarize a pilot run: agreement, score bias, subgroup errors, energy per essay.

Usage: python analyze_pilot.py results/<timestamp> [results/<timestamp2> ...]
Writes <run>/analysis.md for each run directory given (or combined to the first).
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

GROUPS = ["ell_status", "gender", "race_ethnicity", "economically_disadvantaged", "student_disability_status"]


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]) + " |")
    return "\n".join(lines)


def main(dirs: list[str]) -> None:
    out = [f"# Pilot analysis\n\nRuns: {', '.join(dirs)}\n"]
    summaries = []
    for d in map(Path, dirs):
        summaries += json.loads((d / "summary.json").read_text(encoding="utf-8"))
        for f in sorted(d.glob("*__*.csv")):
            res = pd.read_csv(f)
            ok = res.dropna(subset=["pred"]).copy()
            ok["pred"] = ok["pred"].astype(int)
            ok["err"] = ok["pred"] - ok["human"]
            out.append(f"\n## {f.stem}\n")
            out.append(f"- parsed: {len(ok)}/{len(res)}; QWK = {cohen_kappa_score(ok.human, ok.pred, weights='quadratic'):.3f}; "
                       f"exact = {(ok.err == 0).mean():.2f}; within ±1 = {(ok.err.abs() <= 1).mean():.2f}; "
                       f"mean bias (pred−human) = {ok.err.mean():+.2f}")
            out.append(f"- score distribution — human: {ok.human.value_counts().sort_index().to_dict()}; "
                       f"model: {ok.pred.value_counts().sort_index().to_dict()}\n")
            cm = pd.DataFrame(confusion_matrix(ok.human, ok.pred, labels=range(1, 7)),
                              index=pd.Index(range(1, 7), name="human\\model"), columns=range(1, 7))
            out.append(md_table(cm))
            out.append("\n\n**Error by subgroup** (small n in a pilot — descriptive only):\n")
            for g in GROUPS:
                if g not in ok:
                    continue
                t = ok.groupby(g).agg(n=("err", "size"), mean_bias=("err", "mean"),
                                      mae=("err", lambda e: e.abs().mean()))
                out.append(f"\n*{g}*\n\n" + md_table(t))
    s = pd.DataFrame([{k: v for k, v in x.items() if k not in ("idle", "run")} for x in summaries])
    keep = ["model", "device", "n", "parsed", "qwk", "exact_agree", "mean_latency_s",
            "energy_total_wh", "energy_net_wh", "wh_per_essay_net", "cpu_wh", "gpu_wh", "co2_g"]
    out.insert(1, "\n## Overview\n\n" + md_table(s[[c for c in keep if c in s]].set_index("model")) + "\n")
    path = Path(dirs[0]) / "analysis.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out[:2]))
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
