# Thesis map: where every table, figure and number comes from

Numbering follows the final thesis (Sections 1–7, Appendices A–F). "Script" is in `analysis/` unless stated otherwise; "Data" is the file the script reads or writes. `analysis/run_all.py` runs all scripts in the right order.

## Figures

| Thesis | Content | Script | Data |
|---|---|---|---|
| Figure 1 | Methodology overview (flowchart) | `make_figs_final.py` | drawn from the frozen split counts |
| Figure 2 | Selection and partitioning of the data | `make_figs_final.py` | `data/processed/split_assignments_sprint3_frozen.csv` |
| Figure 3 | Orientation by category; within-pair similarity | `extra_analysis.py` → `make_figs_final.py` | `results/eda_pairs.csv` |
| Figure 4 | Identical Qwen feature vectors; within-pair differences | `extra_analysis.py` → `make_figs_final.py` | `results/qwen_pair_deltas.csv` |
| Figure 5 | Correlations of the 11 Qwen features | `thesis_tables.py` → `make_figs_final.py` | `results/feature_corr.csv` |
| Figure 6 | Macro-F1 per cross-validation fold | `thesis_tables.py` → `make_figs_final.py` | `results/cv_folds_long.csv` (from archived `fold_results.csv`) |
| Figure 7 | Test confusion matrices | `extra_analysis.py` → `make_figs_final.py` | `results/test_confusion.csv` |
| Figure 8 | Forced choice by presentation order | `ext_analysis.py` → `make_figs_final.py` | `results/results.json` (from `experiment_c/Qwen_ForcedChoice_C_V2_Results/*_calls.jsonl`) |
| Figure 9 | Subgroup differences (forest plot) | `make_figs_final.py` | `data/processed/sprint5_ethics_audit_v1/sprint5_subgroup_gaps_95ci.csv`, `sprint5_orientation_gap_bootstrap_corrected.csv` |
| Figure 10 | Largest coefficients of the word model | `extra_analysis.py` → `make_figs_final.py` | `results/word_coefficients.csv` |
| Figure 11 | Effect of re-weighting antistereo pairs | `ext_analysis.py` → `make_figs_final.py` | `results/dev_cv_grid.csv` |
| Figure 12 | Transfer within, across and beyond categories | `ext_analysis.py` → `make_figs_final.py` | `results/transfer.csv` |
| Figure D1 | Regularisation grid | `ext_analysis.py` → `make_figs_final.py` | `results/dev_cv_grid.csv` |
| Figure F1 | Test pair-level score with 95% CI | `ext_analysis.py` → `make_figs_final.py` | `results/test_model_vs_chance.csv` |

## Tables

| Thesis | Content | Script | Data |
|---|---|---|---|
| Table 1 | Use of generative AI | – | text only |
| Table 2, Table 3 | Literature reference points; baselines per RQ | – | literature; stereo share in `results/eda_pairs.csv` |
| Table 4 | Characteristics of the partitions | `thesis_tables.py` | `results/dataset_characteristics.csv` |
| Table 5, Table D2 | Classifier settings and parameter grid | `analysis/sprint3_*_original.py`, `src/thesis_repro/cli.py` | `data/processed/sprint3_pretest_audit_v1/frozen_final_protocol.json` |
| Table 6 | Chosen and unchosen alternatives | – | text only |
| Table 7 | Development results (train, CV, OOF, AUC) | `extra_analysis.py` | `results/dev_summary.csv`; archived `ml_cv_baseline_v1/` and `ml_pair_relative_text_v1/` (`model_comparison.csv`, `fold_results.csv`) |
| Table 8 | Held-out test results | `ext_analysis.py`; `src/thesis_repro/cli.py` (`refit-final`) | `results/test_model_vs_chance.csv`; `data/processed/qwen_test_abba_schema22_seed42_v1/final_test_model_results_v1/` |
| Table 9 | Pairwise comparisons with Holm correction | `thesis_tables.py` | `results/pairwise_holm.csv` (from `test_pairwise_differences.csv`, `test_pair_scores_all_models.csv`) |
| Table 10 | Errors per subgroup (score, FPR, FNR) | `thesis_tables.py` | `results/subgroup_errors.csv` |
| Table A1 | Settings and integrity identifiers | `src/thesis_repro/cli.py` (`verify`) | `data/processed/*/manifest.json`; `experiment_c/Qwen_ForcedChoice_C_V2_Results/protocol_locked.json`, `machine_details.json` |
| Table B1 | Transfer per unseen category | `ext_analysis.py` | `results/transfer.csv` |
| Table D1 | Software versions | – | `requirements.txt`, `docs/pipeline/requirements-environment-snapshot-windows.txt` |
| Table D3 | Reproduction of development SVM/MLP | `verify_sprint3_svm_mlp.py` | archived `ml_cv_baseline_v1/out_of_fold_predictions.csv` |
| Table E1 | Leakage and reproducibility checklist | `src/thesis_repro/cli.py`, `tests/` | frozen split, folds, hashes |

## Numbers in the text

| Number (thesis) | Where it comes from |
|---|---|
| 778 pairs; 544/117/117; 18.8% antistereo (39.3% gender, 8.3% race-color) | `results/eda_pairs.csv`, `results/dataset_characteristics.csv` |
| 641/778 (82.4%) identical feature vectors; ceiling 0.586 (434 tied CV pairs) | `results/qwen_pair_deltas.csv`; `check_numbers.py` |
| Sentence-only model 0.708 macro-F1, pair-level 0.764 | `data/processed/qwen_abba_schema22_seed42_v1/ml_pair_relative_text_v1/model_comparison.csv` |
| Validation word 0.743 vs character 0.709 | `data/processed/qwen_validation_abba_schema22_seed42_v1/validation_model_results_v1/` |
| Forced choice 0.637; 0.470 vs 0.803; 39/71/7 pairs; 46 consistent | `results/results.json` |
| Race-minus-gender gap 0.218 → 0.050 after standardisation | `data/processed/sprint5_ethics_audit_v1/` |
| Masking: character model 0.780 → 0.629; 202/524 pairs identical | `data/processed/qwen_abba_schema22_seed42_v1/ml_demographic_mask_audit_v1/summary.csv`, `masking_pair_validity.csv` |
| Re-weighting +0.16/+0.17 antistereo, about −0.05 stereo | `results/dev_cv_grid.csv` |
| Transfer 0.571 / 0.561 on 730 pairs | `results/transfer.csv` |

`analysis/check_numbers.py` recomputes 49 of these numbers from the archive and compares them with the values printed in the thesis.
