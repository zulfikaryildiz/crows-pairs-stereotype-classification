# Pair-ranking metric correction — Sprint 6 (31 October 2026)

## Problem found in audit of baseline `f281074`

The integrated `src/thesis_repro/end_to_end.py` previously reported `pair_ranking_accuracy` as the fraction of pairs for which `score(sent_more) > score(sent_less)`. Tied scores were counted as 0. In `sprint_analysis.pair_credits()` and `sprint5_bootstrap.pair_arrays()`, the archived protocol instead uses **1 for a positive margin, 0.5 for a tie and 0 for a negative margin**. This discrepancy materially affects tie-heavy Qwen features.

## Transparent correction for newly generated runs

For each held-out `pair_id`, let `p_more` and `p_less` be the same classifier's positive-class probabilities. The new `end_to_end.performance()` reports:

- `pair_ranking_accuracy = mean(1 if p_more > p_less else 0.5 if equal else 0)` — **tie-aware**, consistent with Sprint 3–5 analysis and bootstrap;
- `pair_ranking_strict_win_rate = mean(p_more > p_less)` — **legacy definition retained under an explicit key**;
- `pair_ranking_tie_count = number of exactly equal-score pairs`.

Pairs missing either label are rejected rather than silently affecting the mean. An exact equality test is used, as in the historical `sprint_analysis` and `sprint5_bootstrap` code (no newly invented floating-point tolerance).

The change affects **the interpretation and reporting of pair-ranking, not the fitted classifiers, predictions, test splits, accuracy, macro-F1 or ROC-AUC**. No hyperparameter selection or test-set tuning is performed.

## Integrity and reporting rules

1. Do **not** overwrite prior `outputs/.../run_summary.json` or any `data/processed/` historical artefacts. Existing baseline runs showing Qwen strict-win 0.08547008547008547 remain valid as **strict-win** calculations; they are **not** the tie-aware pair-ranking credit.
2. Run the patched pipeline in a new ignored `outputs/` subdirectory, compare the four preserved macro-F1 values and record the corrected pair-ranking fields.
3. Two new unit tests check a correct/wrong/tied triplet and incomplete-pair rejection. Baseline `f281074` had **25/25 Windows tests**; after commit `ab59088`, **27/27 passed** in a separate Windows clone with a clean Python 3.13 environment (1 November 2026).
4. Record the new commit ID and Windows test evidence in the final submission proof. This corrective maintenance is not part of the historical original model-selection pipeline.

This is **not** proof of byte-identical historical Qwen generation. The full original Ollama request template remains unavailable.
