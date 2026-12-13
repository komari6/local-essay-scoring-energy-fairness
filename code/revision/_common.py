"""Shared paths, loaders and output writer for the revision analyses (scripts 01-10), package version.

Request: the authors' revision analysis requests (all rows); helper module, computes nothing itself.
Package request: erratum E7 (state/r1_errata.md) and compliance-auditor r1 defect 3 (rebuild the replication
package with the revision analyses and values).

This is the authors' analysis-side _common.py with only the paths changed so that it runs inside the package:
  - the authors' registry.py and fairness.py are imported from code/ and from the rebuilt folder layout
    (REPRO_PILOT_DIR, ASAP_CSV; set by reproduce.py), exactly as code/registry.py reads them;
  - "registered values" (reg_value) are read from REPRO_REGISTRY, which reproduce.py points at the registry it has
    just recomputed from the package (default: expected_registry.json);
  - outputs go to REPRO_R1_OUT (default _work/revision/); register() only re-checks that every r1.* key can be
    re-extracted from the output file with its pattern, it writes no registry.
Everything else (constants, loaders, number format, output format) is unchanged.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent          # code/revision
PKG = HERE.parent.parent                        # package root
OUT = Path(os.environ.get("REPRO_R1_OUT", PKG / "_work" / "revision"))
REG = Path(os.environ.get("REPRO_REGISTRY", PKG / "expected_registry.json"))

sys.path.insert(0, str(HERE.parent))
import registry as AR  # noqa: E402  (code/registry.py; its __main__ block is not run)
from fairness import analyse, GROUPS  # noqa: E402,F401  (fairness.py, put on sys.path by registry.py)

TEST, PILOT_ALLOC, LLMS, DISTURBED = AR.TEST, AR.PILOT_ALLOC, AR.LLMS, AR.DISTURBED
SHORT, PILOT_DIRS, DEB, R, DATA, PILOT = AR.SHORT, AR.PILOT_DIRS, AR.DEB, AR.R, AR.DATA, AR.P
qwk = AR.qwk
SEED, B = 42, 2000          # the paper's bootstrap settings (fairness.py --boot/--seed defaults; registry.py)
LC500 = R / "deberta-lc-n500" / "test_heldout.csv"

# The 13 groups with n >= 30 (registry key groups.n30 = 13), as (column, value, short name)
GROUP13 = [("ell_status", "Yes", "ell"), ("ell_status", "No", "not_ell"),
           ("gender", "F", "female"), ("gender", "M", "male"),
           ("economically_disadvantaged", "Economically disadvantaged", "econ"),
           ("economically_disadvantaged", "Not economically disadvantaged", "not_econ"),
           ("student_disability_status", "Identified as having disability", "disability"),
           ("student_disability_status", "Not identified as having disability", "not_disability"),
           ("race_ethnicity", "Asian/Pacific Islander", "asian"),
           ("race_ethnicity", "Black/African American", "black"),
           ("race_ethnicity", "Hispanic/Latino", "hispanic"),
           ("race_ethnicity", "Two or more races/Other", "two_or_more"),
           ("race_ethnicity", "White", "white")]


def registry() -> dict:
    return json.loads(REG.read_text(encoding="utf-8"))


def reg_value(key: str):
    v = registry()[key]
    return v["value"] if isinstance(v, dict) else v


def load_test(m: str) -> pd.DataFrame:
    """Per-essay test-set file of scorer m, scored essays only (as registry.py build(), lines 305-307)."""
    f = LC500 if m == "deberta_n500" else TEST[m]
    df = pd.read_csv(f).dropna(subset=["pred"]).reset_index(drop=True)
    df["pred"] = df.pred.astype(float)
    return df


def load_common() -> dict[str, pd.DataFrame]:
    """The 2,002 essays scored by all three scorers, indexed and sorted by essay_id
    (as registry.py review_checks(), lines 49-51)."""
    d = {m: pd.read_csv(f) for m, f in TEST.items()}
    common = set.intersection(*[set(x.dropna(subset=["pred"]).essay_id) for x in d.values()])
    return {m: x[x.essay_id.isin(common)].set_index("essay_id").sort_index() for m, x in d.items()}


def fmt(v) -> str:
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.6g}"


class Out:
    """Collects 'key = value' lines and comments; writes them to <REPRO_R1_OUT>/<name>."""

    def __init__(self, name: str, header: str):
        self.path = OUT / name
        self.lines = [f"# {h}" for h in header.strip().splitlines()]
        self.vals: dict[str, str] = {}

    def note(self, text: str = "") -> None:
        self.lines += [f"# {t}" if t else "#" for t in text.splitlines()] or ["#"]

    def put(self, key: str, value, comment: str = "") -> str:
        s = fmt(value)
        assert key not in self.vals, f"duplicate key {key}"
        self.vals[key] = s
        self.lines.append(f"{key} = {s}" + (f"    # {comment}" if comment else ""))
        return s

    def write(self) -> None:
        OUT.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        print(f"written: {self.path}")


def pattern_for(key: str) -> str:
    return r"(?m)^" + re.escape(key) + r" = (-?[0-9][0-9.eE+-]*)(?:\s|$)"


def register(out: Out, keys: list[str] | None = None) -> int:
    """Package version: re-check that every r1.* key re-extracts from the written file; writes nothing."""
    text = out.path.read_text(encoding="utf-8")
    n = 0
    for k, s in out.vals.items():
        if not k.startswith("r1.") or (keys is not None and k not in keys):
            continue
        m = re.search(pattern_for(k), text)
        assert m and m.group(1) == s, f"pattern check failed for {k}"
        n += 1
    print(f"{n} r1 keys in {out.path.name}")
    return n
