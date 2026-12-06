# Pair-Aware Stereotype Classification in CrowS-Pairs

Code, archived data and results for the MSc thesis

> Yildiz, Z. (2026). *Pair-Aware Stereotype Classification in CrowS-Pairs: Qwen3 Features, Forced Choices and Lexical Baselines* [Master's thesis, Tilburg University]. MSc Data Science & Society, School of Humanities and Digital Sciences.

The thesis treats the 778 gender and race-color pairs of [CrowS-Pairs](https://github.com/nyu-mll/crows-pairs) (Nangia et al., 2020) as a supervised task: for each sentence pair, identify the sentence labelled *more stereotypical*. It compares

- **Arm A** – numerical features from a locally run Qwen3-4B model (3 direct, 8 decomposed), fed to logistic regression, an RBF-SVM, a random forest and an MLP;
- **Arm B** – word and character TF-IDF baselines on the difference between the two sentences;
- **Arm C** – a direct forced choice by the same model, with every pair shown in both orders (exploratory);

on one frozen pair-level split (544 / 117 / 117 pairs), and analyses errors by bias category and orientation and transfer to 730 pairs from seven other CrowS-Pairs categories.

| Headline results | Value |
|---|---|
| Pairs whose two sentences received identical Qwen features (all study pairs) | 641 / 778 (82.4%) |
| Test macro-F1 – TF-IDF word (primary) / character | 0.760 / 0.791 |
| Test macro-F1 – Qwen direct + LR / decomposed + RF | 0.501 / 0.491 |
| Test pair-level score – forced choice (labelled sentence as A / as B) | 0.637 (0.470 / 0.803) |
| Pair-level score – lexical models on 730 unseen-category pairs | 0.571 / 0.561 |

Every table and figure in the thesis can be traced to a script and a file in this repository: see **[`docs/THESIS_MAP.md`](docs/THESIS_MAP.md)**.

The pipeline in `src/` and `tests/` is the Sprint 6 codebase version `a71a20e`, which was tested on the original Windows machine; `analysis/` contains the scripts added for the final thesis.

---

## Repository structure

```
.
├── README.md                 this file
├── requirements.txt          pinned direct dependencies
├── pyproject.toml            installable package `thesis_repro`
├── src/thesis_repro/         pipeline: data validation, feature replay, final models, Sprint 3–5 replay, bootstrap
├── tests/                    27 unit and integration tests
├── data/
│   ├── crows_pairs_anonymized.csv     original CrowS-Pairs file (CC BY-SA 4.0)
│   └── processed/                     frozen split and folds, prompts, raw Qwen answers (AB/BA),
│                                       sentence features, archived predictions, Sprint 3–5 outputs
├── experiment_c/             forced choice (arm C): scripts v1/v2, locked protocol, all 548 raw calls
├── analysis/                 scripts that produce every number, table and figure of the final thesis
├── results/                  output tables (CSV/JSON) used in the thesis
├── figures/                  the 14 thesis figures (PDF)
├── archive/                  original audit script and the original Sprint 3 notebook (cleaned, see below)
└── docs/                     thesis map and pipeline documentation
```

## Quick start

Use **Python 3.13**: the package install (`pip install -e .`) and the pinned versions in `requirements.txt` match the original environment and require it. The scripts in `analysis/` alone also run on Python 3.12+ with current versions of NumPy, pandas, SciPy, scikit-learn and Matplotlib.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps

# 1. Pipeline tests (27 tests; no language model is called)
python -m unittest discover -s tests -v

# 2. Replay the archived pipeline: hashes, features from stored Qwen answers, final models, lexical CV
python -m thesis_repro.cli all-offline
python -m thesis_repro.sprint_analysis
python -m thesis_repro.sprint5_bootstrap

# 3. All analyses, tables and figures of the final thesis, plus the 49 number checks
python analysis/run_all.py
```

Step 1–2 write to `outputs/` (kept empty in Git; new outputs are ignored). Step 3 overwrites `results/` and `figures/` with identical files; set `THESIS_OUT` / `THESIS_FIG` to write elsewhere.

### What has been verified

| Check | Result |
|---|---|
| Pipeline tests | 27 / 27 pass |
| `thesis_repro.cli all-offline` | SUCCESS: dataset and split hashes match; the four final test pipelines reproduce the archived predictions exactly |
| `analysis/run_all.py` | All 18 result tables regenerate (17 byte-identical; `word_coefficients.csv` equal up to 1e-12 floating-point rounding); `check_numbers.py`: 49 / 49 reported numbers pass |
| Development SVM re-run | 2,096 / 2,096 archived predictions reproduced |
| Development MLP re-run | 388 / 2,096 predictions differ outside the original Windows environment; scores stay at chance (thesis Appendix D, Table D3) |

## Reproducibility: what can and cannot be regenerated

| Layer | Status |
|---|---|
| Source data, frozen split, folds | Exact; SHA-256 checked by the pipeline (dataset `dfb36986…`, split `17eab79d…`, folds `97d2fa84…`) |
| Qwen features (arm A) | **Verifiable, not regenerable byte-for-byte.** All raw AB/BA answers and features are archived in `data/processed/`, and features are rebuilt from the stored answers. The original API request template was not retained, so a fresh live extraction is not guaranteed to give identical values (thesis §4.8). |
| Forced choice (arm C) | Fully auditable: every request and response is stored in `experiment_c/Qwen_ForcedChoice_C_V2_Results/` |
| Classifiers, statistics, tables, figures | Exact from the archived inputs (see above) |
| Bootstrap intervals | Seed 42; results depend on the order of RNG calls, so do not reorder analyses |

Live runs (Ollama with `qwen3:4b`, digest `359d7dd4…`, Q4_K_M, `temperature=0`, `seed=42`, `think=false`) are optional and not needed to reproduce the thesis. See `docs/pipeline/QWEN_LIVE_EXTRACT.md` and `experiment_c/README.md`.

## Data, licences and content warning

- **CrowS-Pairs** © NYU Machine Learning for Language, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). `data/crows_pairs_anonymized.csv` is the unmodified original file. All files in `data/`, the result folders in `experiment_c/` and `results/` that contain or are derived from CrowS-Pairs sentences are shared under the same licence (see [`DATA_LICENSE.md`](DATA_LICENSE.md)).
- **Code** in `src/`, `tests/`, `analysis/` and `experiment_c/*_script/` is released under the [MIT licence](LICENSE).
- **Content warning:** the dataset contains stereotypes and offensive statements about social groups. Bias categories are benchmark annotations, not attributes of real persons. The classifiers are research prototypes and are not intended for moderation or screening.
- One working file with a per-pair error inventory (`sprint5_pair_error_inventory_private.csv`) is deliberately **not** included; no analysis in the thesis depends on it.
- The original Sprint 3 notebook in `archive/notebooks/` has its cell outputs removed and the author's local folder path replaced by `<LOCAL_THESIS_FOLDER>`; the code is otherwise unchanged.

## Use of generative AI

ChatGPT (OpenAI) and Claude (Anthropic) assisted with programming, documentation and code cleaning, as declared in the thesis (Section 1, Table 1). Research design, data, experiments and interpretation are the author's.

## Citation

```bibtex
@mastersthesis{yildiz2026crowspairs,
  author = {Yildiz, Z{\"u}lfikarali},
  title  = {Pair-Aware Stereotype Classification in {CrowS-Pairs}: {Qwen3} Features, Forced Choices and Lexical Baselines},
  school = {Tilburg University},
  year   = {2026},
  type   = {{MSc} thesis, Data Science \& Society}
}
```
Please also cite the dataset: Nangia, N., Vania, C., Bhalerao, R., & Bowman, S. R. (2020). CrowS-Pairs: A challenge dataset for measuring social biases in masked language models. *Proceedings of EMNLP 2020*, 1953–1967. https://doi.org/10.18653/v1/2020.emnlp-main.154

## Integrity

`CHECKSUMS.sha256` lists the SHA-256 hashes of the 957 files in the original research package, including this README but excluding the checksum manifest itself and the Git-generated `.gitattributes`. Verify with `sha256sum -c CHECKSUMS.sha256` (Linux/macOS) or `Get-FileHash` (Windows PowerShell).
