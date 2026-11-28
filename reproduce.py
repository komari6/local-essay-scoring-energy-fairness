"""Reproduce every number reported in the paper from this repository plus your own copy of ASAP 2.0.

    python reproduce.py --asap path/to/ASAP2_train_sourcetexts.csv

The repository holds only essay IDs and model outputs. This script joins them with the ASAP 2.0 file
(human score, prompt, demographics), rebuilds the original folder layout in ./_work, recomputes all
quantities with code/registry.py, and compares them with expected_registry.json (the values in the paper).
Exit code 0 = every quantity matches.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
JOIN_COLS = ["prompt_name", "gender", "race_ethnicity", "ell_status", "economically_disadvantaged",
             "student_disability_status"]


def rehydrate(csv: Path, asap: pd.DataFrame, dst: Path) -> None:
    df = pd.read_csv(csv)
    if "essay_id" in df.columns and "pred" in df.columns:
        df = df.merge(asap[["essay_id", "score"] + JOIN_COLS], on="essay_id", how="left", validate="one_to_one")
        if df.score.isna().any():
            raise SystemExit(f"{csv.name}: {df.score.isna().sum()} essay IDs not found in the ASAP 2.0 file")
        df = df.rename(columns={"score": "human"})
        df["human"] = df.human.astype(int)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asap", required=True, help="ASAP2_train_sourcetexts.csv from the ASAP 2.0 release")
    ap.add_argument("--tol", type=float, default=1e-9, help="relative tolerance for the comparison")
    a = ap.parse_args()

    asap = pd.read_csv(a.asap).drop(columns=[f"source_text_{i}" for i in range(1, 5)], errors="ignore")
    work = HERE / "_work"
    if work.exists():
        shutil.rmtree(work)
    pilot = work / "pilot"
    run_dirs = list((HERE / "results").iterdir()) + list((HERE / "results_excluded").iterdir())
    for d in run_dirs:
        for f in d.iterdir():
            dst = pilot / "results" / d.name / f.name
            if f.suffix == ".csv" and not f.name.startswith(("split_", "fairness", "payback", "summary")):
                rehydrate(f, asap, dst)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, dst)
    ids = pd.read_csv(HERE / "splits" / "device_sample_100_ids.csv")
    (pilot / "data").mkdir(parents=True)
    ids.merge(asap, on="essay_id", how="left").to_csv(pilot / "data" / "pilot_sample_100.csv", index=False)
    shutil.copy(HERE / "code" / "fairness.py", pilot / "fairness.py")

    os.environ["REPRO_PILOT_DIR"] = str(pilot)
    os.environ["ASAP_CSV"] = str(Path(a.asap).resolve())
    sys.path.insert(0, str(HERE / "code"))
    import registry  # noqa: E402  (reads the environment variables at import)

    got = registry.build()
    want = json.loads((HERE / "expected_registry.json").read_text(encoding="utf-8"))
    bad = []
    for k, v in want.items():
        if k not in got:
            bad.append(f"missing: {k}")
        elif isinstance(v, (int, float)) and not math.isclose(got[k], v, rel_tol=a.tol, abs_tol=1e-12):
            bad.append(f"differs: {k} expected {v} got {got[k]}")
    extra = set(got) - set(want)
    print(f"{len(want)} quantities checked, {len(bad)} differ, {len(extra)} extra")
    for b in bad[:50]:
        print("  ", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
