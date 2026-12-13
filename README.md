# Replication materials: local essay scoring, accuracy, energy and fairness

This repository holds the code, data splits, per-essay model outputs and energy measurements behind the paper *"Fine-Tuned or Zero-Shot Prompted? Accuracy, Energy, and Fairness of Local Essay Scoring on a Consumer Laptop"* (IEEE Access). With your own copy of ASAP 2.0, every number in the paper can be recomputed in one command.

**Release:** `v1.1-revision` (revised manuscript). It adds the analyses of the revision (`code/revision/`, `results/revision/`) and their values to `expected_registry.json`. The earlier release `v1.0-submission` matches the first submission.

## What is here, and what is not

| Folder | Contents |
|---|---|
| `code/` | Every script used in the study (listed below). |
| `splits/` | Essay IDs of the 100-essay device sample and of the train, validation and test splits (seed 42). |
| `results/` | One folder per run used in the paper: per-essay predictions, raw model output, latency, energy (`summary.json`, `train.json`) and run logs. |
| `results/repeat2-*`, `results/repeat3-*` | Second and third measurement of every configuration on the 100-essay device sample (logs in `results/extra_logs/`). |
| `results/deberta-lc-n*` | Learning curve: the encoder trained on the first 500 to 10,000 training essays (`code/run_extra.py` gives the exact commands). |
| `results_excluded/` | Runs that were measured but **not** used. Each has a `README.txt` explaining why: a "CPU" run that used the GPU, and two training runs whose energy was inflated by GPU-memory spill. They are kept for transparency. |
| `code/revision/` | The analyses added in the revision (`01_*.py` to `10_*.py`, helper `_common.py`); see below. |
| `results/revision/` | Their reference outputs (`key = value` text files, as produced by the authors), for checking. Per-essay files carry essay IDs and model or baseline predictions only. |
| `expected_registry.json` | Every quantity reported in the paper, as computed by the authors (original keys, and the revision's keys starting with `r1.`). |
| `reproduce.py` | Recomputes all of those quantities and compares them with `expected_registry.json`. |

**Not included:**
- **The ASAP 2.0 corpus itself:** no essay text, human scores, prompts or demographic fields. Download it from its official source (Crossley et al., 2025; Kaggle dataset "ASAP 2.0: Automated Student Assessment Prize") and pass the file `ASAP2_train_sourcetexts.csv` to `reproduce.py`. The run logs show `human=?` where the original printed the human score.
- **The fine-tuned DeBERTa weights** (about 700 MB). They are not needed to reproduce the reported numbers, and `code/train_deberta.py` recreates them.

## Reproduce the numbers in the paper (about 5 minutes on a laptop CPU)

```
pip install -r requirements.txt
python reproduce.py --asap path/to/ASAP2_train_sourcetexts.csv
```

Expected output: `total: N quantities checked, 0 differ`. The script rejoins the essay IDs with ASAP 2.0, recomputes agreement, fairness (with bootstrap confidence intervals and a fixed seed), energy ratios and payback points with `code/registry.py`, then runs the revision analyses in `code/revision/` on the same rebuilt files, and compares every value with `expected_registry.json` (relative tolerance `--tol`, default 1e-9, for both parts; the revision scripts print and register values to 6 significant digits). On first use it downloads the DeBERTa-v3 tokenizer from Hugging Face; this is needed for the truncation statistic. The revision analyses (bootstrap resampling, 2,000 draws each) add several minutes; `--skip-revision` checks only the original quantities.

## Revision analyses (`code/revision/`, release v1.1-revision)

Each script reads only the files of this repository plus ASAP 2.0, reuses the constants and functions of `code/registry.py` and `code/fairness.py` by import, prints "as coded" rows that must reproduce the original registry values, and writes a `key = value` file to `_work/revision/`. The keys starting with `r1.` are those the revised paper reports.

| Script | Purpose |
|---|---|
| `01_length_baseline.py` | Essay-length (word count) baselines on the held-out test set, fitted on the training split and on the 500-essay subset. |
| `02_calibration.py` | Whether zero-shot scores can be calibrated from saved predictions without leakage (exploratory). |
| `03_bootstrap_qwk.py` | Bootstrap 95% intervals for each scorer's test-set QWK and for paired QWK differences (uses the output of 01). |
| `04_csd_contrasts.py` | All paired conditional-score-difference contrasts between scorers, per group, with multiplicity adjustment. |
| `05_kelley_sensitivity.py` | Reliability-bounded sensitivity check of the rating-error reading of the CSD pattern (exploratory). |
| `06_spearman_rounded.py` | Spearman's rho with DeBERTa's predictions rounded to integer scores. |
| `07_group_qwk_reweighted.py` | Within-group QWK reweighted to a common score mix, with bootstrap intervals. |
| `08_energy.py` | Energy from the saved logs: test-set energy, scorer ratios per device, ratios without the fixed memory estimate, payback points. |
| `09_repeatability.py` | Repeatability over every configuration, idle-power check, and the list of runs left out of any figure. |
| `10_score_changes.py` | Essays whose score changed between configurations (device, engine build), with exact 95% intervals. |

To run one script on its own, run `reproduce.py` once (it builds `_work/`), then set `REPRO_PILOT_DIR=_work/pilot`, `ASAP_CSV=<your file>` and `REPRO_REGISTRY=_work/registry_recomputed.json` and run `python code/revision/<script>`.

## Re-run the experiments (hardware needed)

The measurements themselves cannot be reproduced bit for bit: energy depends on the machine, and the paper shows that even scores can change across devices. The setup used:

- **Hardware:** a laptop with an Intel Core i7-14650HX, an NVIDIA RTX 4050 Laptop GPU (6 GB) and Windows 11, on mains power.
- **Energy measurement:** CodeCarbon 3.3.2 in offline mode, sampling every 1 s. CPU energy comes from RAPL via the Windows Energy Meter Interface, GPU energy from NVML, and RAM is a fixed estimate.
- **Zero-shot models:** LM Studio with llama.cpp 2.80.1, using the `cuda12` build for GPU runs and the CPU-only `avx2` build for CPU runs. Models: `qwen/qwen3.5-2b`, `qwen/qwen3.5-4b`, `qwen/qwen3.5-9b` and `google/gemma-4-e4b`, all GGUF Q4_K_M. Temperature 0, `reasoning_effort: "none"`.
- **Fine-tuned model:** `microsoft/deberta-v3-base`, PyTorch 2.11 with CUDA 12.8, micro-batch 2, 8 gradient-accumulation steps, 2 epochs, bf16.

| Script | Purpose |
|---|---|
| `make_sample.py` | Draws the 100-essay device sample. |
| `grade_pilot.py` | Zero-shot scoring through LM Studio with energy measurement. Use `--devices gpu cpu` and `--csv` for the sample or the test set. |
| `train_deberta.py` | Fine-tunes DeBERTa (training energy measured), then scores the test set and the 100-essay sample on GPU and CPU. |
| `analyze_pilot.py`, `fairness.py`, `compare_fairness.py`, `payback.py` | Agreement, subgroup fairness and payback analyses. |
| `registry.py` | Recomputes every quantity of the original analyses (the revision analyses are in `code/revision/`). |
| `test_energy.py` | A sanity check that CodeCarbon reads real CPU energy on your machine. |

Paths in the logs have been replaced by `<HOME>`, `<PROJECT>`, `<user>` and `<host>`. CodeCarbon's grid country is read from the environment variable `CODECARBON_COUNTRY` (default `USA`). It changes only the CO₂ estimate, which the paper does not report; energy in Wh does not depend on it.

## Licence

Code: MIT License. Results and documentation: CC BY 4.0. See `LICENSE`. ASAP 2.0 is subject to its own licence and is not redistributed here.

## Citation

The citation will be added when the article is published.
