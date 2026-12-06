# Analysis scripts

These scripts produce every table, figure and reported number of the final thesis from the archived files. They call no language model.

```bash
python analysis/run_all.py          # runs everything below in order
```

| Script | Produces | Thesis |
|---|---|---|
| `config.py` | paths (`data/`, `experiment_c/…V2_Results/`, `results/`, `figures/`); override with `THESIS_EVIDENCE`, `THESIS_EXPC`, `THESIS_OUT`, `THESIS_FIG` | – |
| `ext_analysis.py` | forced-choice summary from the raw calls, C grid and re-weighting on the development folds, category transfer and the 730 unseen pairs, test pair-level scores, bootstrap intervals and sign-flip tests | Fig. 8, 11, 12, D1, F1; Tables 8, B1 |
| `extra_analysis.py` | EDA, Qwen tie counts and within-pair differences, development summary, word-model coefficients (refit on 661 non-test pairs), confusion counts | Fig. 3, 4, 7, 10; Table 7 |
| `orientation_check.py` | check that the benchmark orientation field matches the documented label direction | §4.2 |
| `thesis_tables.py` | partition table, Holm-adjusted pairwise tests with pairs won/lost/tied, subgroup FPR/FNR, feature correlations, fold-level CV scores | Tables 4, 9, 10; Fig. 5, 6 |
| `make_figs_final.py` | all 14 figures at the template text width (336 pt), fonts 8.8–9.5 pt, included at 100% | Fig. 1–12, D1, F1 |
| `check_numbers.py` | recomputes 49 numbers from the archive and compares them with the thesis | – |
| `verify_sprint3_svm_mlp.py` | re-runs the development SVM and MLP with the original settings and compares with the archived predictions | Table D3 |
| `sprint3_cv_training_cell197_original.py`, `sprint3_model_definitions_original.py` | the original Sprint 3 training code (classifier definitions and CV loop), kept unchanged for provenance | Tables 5, D2 |

**Randomness.** Bootstrap (10,000 resamples over pairs) and randomisation tests use `numpy.random.default_rng(42)`. Results depend on the order of RNG calls, so do not reorder the analyses in `ext_analysis.py`.

**No test-set tuning.** The C grid, re-weighting and category-transfer analyses use non-test pairs only. Test comparisons use the archived frozen predictions and the stored forced-choice calls.

**Verified.** Running `run_all.py` in a clean copy of this repository (Python 3.13, NumPy 2.5, pandas 3.0, scikit-learn 1.9) regenerated all 18 files in `results/` (17 byte-identical, `word_coefficients.csv` equal up to 1e-12), and `check_numbers.py` passed 49/49. The development MLP is sensitive to the numerical environment (388/2,096 predictions differ outside the original Windows machine); the SVM is reproduced exactly.
