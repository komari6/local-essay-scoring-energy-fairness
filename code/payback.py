"""Energy payback of fine-tuning: after how many graded essays does DeBERTa's one-off
training energy become cheaper than grading with a zero-shot local LLM?

  N* = E_train / (e_llm - e_deberta)      (per-essay energies, same device class)

Reported for both net energy (minus idle baseline) and total energy.
Usage: python payback.py results/deberta-<ts> results/<llm run dir> [more llm run dirs...]
"""
import json
import sys
from pathlib import Path

import pandas as pd


def load(d: Path) -> list[dict]:
    return json.loads((d / "summary.json").read_text(encoding="utf-8"))


def main(deb_dir: str, llm_dirs: list[str]) -> None:
    deb = Path(deb_dir)
    train = json.loads((deb / "train.json").read_text(encoding="utf-8"))
    deb_runs = load(deb)
    llm = [r for d in llm_dirs for r in load(Path(d))]
    rows = []
    for L in llm:
        for D in deb_runs:
            for kind, e_tr, e_l, e_d in [
                ("net", train["energy_net_wh"], L["wh_per_essay_net"], D["wh_per_essay_net"]),
                ("total", train["energy_total_wh"], L["energy_total_wh"] / L["n"], D["energy_total_wh"] / D["n"]),
            ]:
                saving = e_l - e_d
                rows.append({"llm": L["model"].split("/")[-1], "llm_device": L["device"], "llm_qwk": round(L["qwk"], 3),
                             "deberta_device": D["device"], "deberta_bs": D.get("batch_size"),
                             "deberta_qwk": round(D["qwk"], 3), "energy": kind,
                             "llm_wh_per_essay": round(e_l, 5), "deberta_wh_per_essay": round(e_d, 5),
                             "train_wh": round(e_tr, 1),
                             "payback_essays": round(e_tr / saving) if saving > 0 else None})
    df = pd.DataFrame(rows)
    df.to_csv(deb / "payback.csv", index=False)
    head = (f"Training: {train['train_n']} essays, {train['epochs']} epochs, "
            f"{train['run']['seconds'] / 60:.0f} min, total {train['energy_total_wh']:.1f} Wh, "
            f"net {train['energy_net_wh']:.1f} Wh; best val QWK {train['best_val_qwk']:.3f}; "
            f"held-out test QWK {train['test_qwk']:.3f} (n={train['test_n']})")
    print(head)
    same = df[(df.llm_device == df.deberta_device)]
    print(same.to_string(index=False))
    print(f"\nwritten: {deb / 'payback.csv'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
