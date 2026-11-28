"""Draw a fixed pilot sample from ASAP 2.0 so every model/device scores the same essays.

Allocation: proportional to the score distribution, with a floor per score level
(score 6 is <1% of essays). Within each score level essays are drawn at random,
so prompts and demographic groups appear roughly in their natural proportions.
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=r"<PROJECT>\Data\ASAP2_train_sourcetexts.csv")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--floor", type=int, default=8)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default=str(Path(__file__).parent / "data" / "pilot_sample_100.csv"))
a = ap.parse_args()

df = pd.read_csv(a.src).drop(columns=[c for c in ["source_text_1", "source_text_2",
                                                  "source_text_3", "source_text_4"]], errors="ignore")
share = df["score"].value_counts(normalize=True).sort_index()
alloc = {s: max(a.floor, round(p * a.n)) for s, p in share.items()}
# trim the largest groups until the total equals n
while sum(alloc.values()) > a.n:
    s = max(alloc, key=lambda k: alloc[k])
    alloc[s] -= 1

parts = [df[df["score"] == s].sample(n=k, random_state=a.seed) for s, k in alloc.items()]
sample = pd.concat(parts).sample(frac=1, random_state=a.seed).reset_index(drop=True)

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
sample.to_csv(a.out, index=False)
print("allocation per score:", alloc)
for c in ["prompt_name", "ell_status", "gender", "race_ethnicity", "economically_disadvantaged"]:
    print(f"\n{c}:\n{sample[c].value_counts(dropna=False).to_string()}")
print(f"\nwords per essay: mean={sample.full_text.str.split().str.len().mean():.0f}")
print(f"saved {len(sample)} essays -> {a.out}")
