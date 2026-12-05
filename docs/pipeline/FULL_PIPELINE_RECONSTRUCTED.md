# Sprint 6 — complete reconstructed pipeline, and historical fidelity boundary

## What this adds

`src/thesis_repro/end_to_end.py` starts at the unchanged CrowS-Pairs source dataset, applies the original 778-pair filter and frozen pair splits, processes Qwen A/B and B/A responses into eleven sentence features, fits the four frozen-spec final models on 661 development pairs, and calculates final metrics on 117 held-out test pairs. The output includes a fresh feature table, four-model predictions, a manifest and a summary. It never writes to `data/` or `archive/`.

**There are two distinct execution modes. They MUST NOT be confused.**

1. `--mode archive` (default): 778 pairs processed from **archived historical raw Qwen answers**. This is a fully integrated end-to-end *offline* execution test, with four newly fitted classifiers, but **not a new Qwen inference run**. It should produce the original published classifier metrics. No network/model server is required.
2. `--mode live`: starts with original CrowS-Pairs, generates **NEW** Qwen3:4b local model annotations twice per pair (A/B then B/A), validates all 22 schema scores, writes new pair files atomically, constructs the feature table, and — only after all 778 are available — trains/evaluates the four frozen-spec models. `--execute` is required for any live calls. A new run with only one pair proves one-pair inference, **not full-dataset end-to-end execution**.

## Run: all 778 archived responses through the integrated pipeline (no inference)

```powershell
.\.venv\Scripts\python.exe -m thesis_repro.end_to_end --mode archive
```

Expected: `status: COMPLETED`, `pairs_completed: 778`, `four_frozen_spec_models_new_run` with macro F1 about 0.7604 / 0.7906 / 0.5006 / 0.4914. Output to ignored `outputs/end_to_end_archive_v1/`. One-time run refuses accidental overwrite. To rerun, choose a new `--output` folder under `outputs/` (or use `--resume` for the same verified configuration). New run summaries use tie-aware pair-ranking (win=1, tie=0.5, loss=0), with the prior strict-win metric explicitly retained as a separate field; see `PAIR_RANKING_METRIC_CORRECTION.md`.

## Run: safe local Qwen test (requires local Ollama)

First, **no inference** dry run:

```powershell
.\.venv\Scripts\python.exe -m thesis_repro.end_to_end --mode live --max-pairs 1
```

To execute two calls for the first pair (no commercial inference API):

```powershell
.\.venv\Scripts\python.exe -m thesis_repro.end_to_end --mode live --execute --max-pairs 1
```

The run checks that Ollama version `0.34.2` and the `qwen3:4b` model digest exactly match archived metadata; otherwise it fails rather than silently changing the environment. If the server is unavailable, ensure Ollama is running locally and the model is installed. If run is interrupted after a saved pair, the pair can be reused with `--resume`.

## Optional full **new** inference (significant local compute)

This makes **1,556 Ollama requests** and may take substantial time and energy. Do not run this merely to obtain a historical-metrics match. If you explicitly choose to test the entire new pipeline:

```powershell
.\.venv\Scripts\python.exe -m thesis_repro.end_to_end --mode live --execute --all --resume
```

`--resume` continues from checked saved pair files, skipping already completed pairs, under `outputs/end_to_end_live_v1/`. It also handles the case where a run started with `--max-pairs 1`. Because the original request-construction code is missing (despite the schema hash now matching), these newly collected features and results may differ from the historical experiment even with the same model digest, seed and options.

## Integrity and provenance

- `data/` and `archive/` are immutable historical evidence, and the code verifies existing SHA-256 hashes and split provenance before processing.
- All newly written data and metrics remain inside `outputs/` (Git ignored).
- Live model generation can only be started by explicit `--execute`; optional `--all` authorizes all 778 pairs.
- JSON score validation rejects missing fields, extra fields, booleans, non-numeric values and scores outside `[0,1]`.
- Existing live pair files are validated against input sentences and reused during `--resume`; incomplete pairs are retried.
- Frozen classifiers and splits are read from the locked protocol; test labels never go to Ollama; TF-IDF vectorizer is fitted on development sentences only.
- The original historical `schema_sha256` is `e2e312f80d46934013b7c494e814a8a7385c9dde445233d6dbe2e3da14373655`; the reconstructed `schema22()` reproduces that SHA-256 exactly using default-spaced sorted JSON. However, neither the full historical live request bytes nor regenerated outputs can be certified identical.
- This pipeline does not reproduce the original hyperparameter-search/model-family selection process, masking sensitivity or exact stochastic bootstrap. Those are documented as independent replay/sensitivity analyses, not secretly recreated historical runs.

## Evidence status

- **Code complete:** both modes implemented; one-pair live path needs the user's running Ollama to validate empirically; full live run requires 778 complete pairs.
- **Historical reproducibility:** full offline replay yes; exact original Qwen-from-source no (original request-construction source absent; schema SHA-256 recovered).
- **Assessment criterion 3:** integrated offline chain can be demonstrated end-to-end; a fully new Qwen-from-source chain is executable in code but should not be marked empirically validated until the actual live tests are performed.
