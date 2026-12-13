"""Reproduce every number reported in the paper from this repository plus your own copy of ASAP 2.0.

    python reproduce.py --asap path/to/ASAP2_train_sourcetexts.csv

The repository holds only essay IDs and model outputs. This script joins them with the ASAP 2.0 file
(human score, prompt, demographics), rebuilds the original folder layout in ./_work, and then
  1. recomputes the original quantities with code/registry.py (keys without the "r1." prefix);
  2. runs the revision analyses code/revision/01_*.py ... 10_*.py on the same rebuilt layout and the registry
     recomputed in step 1, and reads their "key = value" output files in ./_work/revision (keys "r1.*");
and compares every value with expected_registry.json (the values in the paper), with the same tolerance rule
for both parts. The revision scripts print values to 6 significant digits, as they were registered.
Exit code 0 = every quantity matches.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
JOIN_COLS = ["prompt_name", "gender", "race_ethnicity", "ell_status", "economically_disadvantaged",
             "student_disability_status"]
R1_SCRIPTS = sorted((HERE / "code" / "revision").glob("[0-9][0-9]_*.py"))  # 01 ... 10 (03 reads 01's output)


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


def compare(want: dict, got: dict, tol: float) -> list[str]:
    bad = []
    for k, v in want.items():
        if k not in got:
            bad.append(f"missing: {k}")
        elif isinstance(v, (int, float)) and not math.isclose(got[k], v, rel_tol=tol, abs_tol=1e-12):
            bad.append(f"differs: {k} expected {v} got {got[k]}")
    return bad


def run_revision(env: dict, out: Path) -> dict:
    """Run the revision scripts in order; return every 'key = value' line of their output files."""
    out.mkdir(parents=True, exist_ok=True)
    for s in R1_SCRIPTS:
        print(f"running code/revision/{s.name} ...", flush=True)
        p = subprocess.run([sys.executable, "-B", str(s)], cwd=HERE, env=env, capture_output=True, text=True)
        (out / f"{s.stem}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        if p.returncode:
            print(f"   FAILED (exit {p.returncode}); last lines of _work/revision/{s.stem}.log:")
            print("   " + "\n   ".join((p.stdout + p.stderr).strip().splitlines()[-8:]))
    got = {}
    for f in sorted(out.glob("*.txt")):
        for key, val in re.findall(r"(?m)^([\w.\-]+) = (-?[0-9][0-9.eE+-]*)(?:\s|$)", f.read_text(encoding="utf-8")):
            got[key] = float(val)
    return got


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asap", required=True, help="ASAP2_train_sourcetexts.csv from the ASAP 2.0 release")
    ap.add_argument("--tol", type=float, default=1e-9, help="relative tolerance for the comparison")
    ap.add_argument("--skip-revision", action="store_true", help="check only the original (non-r1) quantities")
    a = ap.parse_args()

    asap = pd.read_csv(a.asap).drop(columns=[f"source_text_{i}" for i in range(1, 5)], errors="ignore")
    work = HERE / "_work"
    if work.exists():
        shutil.rmtree(work)
    pilot = work / "pilot"
    run_dirs = list((HERE / "results").iterdir()) + list((HERE / "results_excluded").iterdir())
    for d in run_dirs:
        if d.name == "revision":
            continue  # reference outputs of the revision analyses; recomputed below, not inputs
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
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE / "code"))
    import registry  # noqa: E402  (reads the environment variables at import)

    got = registry.build()
    want_all = json.loads((HERE / "expected_registry.json").read_text(encoding="utf-8"))
    want = {k: v for k, v in want_all.items() if not k.startswith("r1.")}
    want_r1 = {k: v for k, v in want_all.items() if k.startswith("r1.")}
    bad = compare(want, got, a.tol)
    extra = set(got) - set(want)
    print(f"original analyses: {len(want)} quantities checked, {len(bad)} differ, {len(extra)} extra")

    bad_r1 = []
    if not a.skip_revision:
        reg = work / "registry_recomputed.json"
        reg.write_text(json.dumps(got, indent=1), encoding="utf-8")
        env = dict(os.environ, REPRO_REGISTRY=str(reg), REPRO_R1_OUT=str(work / "revision"), PYTHONDONTWRITEBYTECODE="1")
        got_r1 = {k: v for k, v in run_revision(env, work / "revision").items() if k.startswith("r1.")}
        bad_r1 = compare(want_r1, got_r1, a.tol)
        print(f"revision analyses: {len(want_r1)} quantities checked, {len(bad_r1)} differ, "
              f"{len(set(got_r1) - set(want_r1))} extra")
    n = len(want) + (0 if a.skip_revision else len(want_r1))
    print(f"total: {n} quantities checked, {len(bad) + len(bad_r1)} differ")
    for b in (bad + bad_r1)[:50]:
        print("  ", b)
    sys.exit(1 if bad or bad_r1 else 0)


if __name__ == "__main__":
    main()
