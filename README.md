# Replication materials: local essay scoring, accuracy, energy and fairness

This repository holds the code, data splits, per-essay model outputs and energy measurements behind the paper *"Fine-tuned or prompted? Accuracy, energy and fairness of local essay scoring on a consumer laptop"*. With your own copy of ASAP 2.0, every number in the paper can be recomputed in one command.

## What is here, and what is not

| Folder | Contents |
|---|---|
| `code/` | Every script used in the study (listed below). |
| `splits/` | Essay IDs of the 100-essay device sample and of the train, validation and test splits (seed 42). |
| `results/` | One folder per run used in the paper: per-essay predictions, raw model output, latency, energy (`summary.json`, `train.json`) and run logs. |
| `results/repeat2-*`, `results/repeat3-*` | Second and third measurement of every configuration on the 100-essay device sample (logs in `results/extra_logs/`). |
| `results/deberta-lc-n*` | Learning curve: the encoder trained on the first 500 to 10,000 training essays (`code/run_extra.py` gives the exact commands). |
| `results_excluded/` | Runs that were measured but **not** used. Each has a `README.txt` explaining why: a "CPU" run that used the GPU, and two training runs whose energy was inflated by GPU-memory spill. They are kept for transparency. |
| `expected_registry.json` | Every quantity reported in the paper, as computed by the authors. |
| `reproduce.py` | Recomputes all of those quantities and compares them with `expected_registry.json`. |

**Not included:**
- **The ASAP 2.0 corpus itself:** no essay text, human scores, prompts or demographic fields. Download it from its official source (Crossley et al., 2025; Kaggle dataset "ASAP 2.0: Automated Student Assessment Prize") and pass the file `ASAP2_train_sourcetexts.csv` to `reproduce.py`. The run logs show `human=?` where the original printed the human score.
- **The fine-tuned DeBERTa weights** (about 700 MB). They are not needed to reproduce the reported numbers, and `code/train_deberta.py` recreates them.

## Reproduce the numbers in the paper (about 5 minutes on a laptop CPU)

```
pip install -r requirements.txt
python reproduce.py --asap path/to/ASAP2_train_sourcetexts.csv
```

Expected output: `N quantities checked, 0 differ`. The script rejoins the essay IDs with ASAP 2.0, recomputes agreement, fairness (with bootstrap confidence intervals and a fixed seed), energy ratios and payback points with `code/registry.py`, and compares every value with `expected_registry.json`. On first use it downloads the DeBERTa-v3 tokenizer from Hugging Face; this is needed for the truncation statistic.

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
| `registry.py` | Recomputes every quantity cited in the paper. |
| `test_energy.py` | A sanity check that CodeCarbon reads real CPU energy on your machine. |

Paths in the logs have been replaced by `<HOME>`, `<PROJECT>`, `<user>` and `<host>`. CodeCarbon's grid country is read from the environment variable `CODECARBON_COUNTRY` (default `USA`). It changes only the CO₂ estimate, which the paper does not report; energy in Wh does not depend on it.

## Licence

Code: MIT License. Results and documentation: CC BY 4.0. See `LICENSE`. ASAP 2.0 is subject to its own licence and is not redistributed here.

## Citation

The citation will be added when the article is published.
