# Sprint 3–5 statistical replay — reconstruction, not original source

## Purpose

This *new* `sprint_analysis.py` module recalculates metrics directly from the **immutable archived predictions**, validates them against corresponding saved tables, and records a machine-readable audit. It never calls Ollama, refits classifiers, changes model selection or overwrites frozen evidence. Run it only after `all-offline` passes.

## On Windows (from the Sprint6 project directory)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m thesis_repro.sprint_analysis
```

The report is `outputs/sprint_analysis/sprint3_5_replay_report.json` (ignored by Git). An error produces non-zero exit status and `FAILED`.

## What is verified

- **Sprint 3**: Pooled OOF macro-F1/AUC for nine Qwen model/representation choices (5 folds each), six pair-relative models (5 folds each). All model/fold macro-F1 values checked against the frozen fold results. Two demographic identity-masking variants: fold-mean F1 independently checked. **Important:** masking is exploratory, not proof of causality.
- **Sprint 4**: Two prespecified lexical models' CV, validation and final-test macro-F1, validation/test AUC, validated against saved phase-comparison table. Test is inspected *read-only*, **not** used to select or tune models. Qwen feature-tie counts checked by original frozen train, validation and test feature tables.
- **Sprint 5**: Recalculate confusion matrices, subgroup macro-F1, FPR/FNR and pair-ranking credit for all six models, two CrowS-Pairs orientation categories (stereo/antistereo), each as ALL/gender/race-color (36 groups). Compare each quantity against the saved corrected orientation table. Confirm point-estimate stereo-minus-antistereo gaps for word and char lexical classifiers. The archive's bootstrap confidence intervals are **not** reconstructed by this module.

## Important differences: three levels of 'reproducibility'

1. **Metric replay** (this module): independently recalculates statistics from saved immutable predictions. It does **not** establish that predictions are generated from scratch.
2. **Refitting** (`thesis_repro.cli all-offline`, already independently tested): reproduces four frozen final models and the 10 TF-IDF CV folds from stored features, without re-running Qwen.
3. **End-to-end raw-data execution** (not verified): original Ollama request-construction source was not preserved. The reconstructed schema matches the historical SHA-256 with default-spaced sorted JSON (see `docs/SCHEMA_HASH_RECOVERY.md`), but the original request template and full historical inference outputs are not proven identical.

The original Sprint 3 nonlexical classifier grid-training scripts, historical original model-selection/ablation generation scripts, full Sprint 5 bootstrap source, and independent external-user **different-machine** test are still open (a separate clone/new venv on the same user Windows machine passed on 31 Oct 2026).

## Data access

The code requires `data/` from the authorized research archive. `data/` and `outputs/` are excluded from Git by design; `git clone` alone does **not** reproduce the experiment. An access-controlled archival dataset distribution protocol, licence review and hash verification are needed before claiming public reproducibility.

## Method choices

- All sentence metrics use macro-F1 of target 0 and 1, and ROC AUC of the saved score.
- Pair ranking is `1` if score(more) > score(less), `0.5` on equality and `0` otherwise. (Scores are raw decision margins or probabilities per saved model.)
- All analyses group by *pair_id*, not sentence-level random splitting.
- CrowS-Pairs `stereo_antistereo` is a supplied metadata field describing original pair orientation, **not a classifier prediction**.
- The difference between pooled OOF F1 and mean fold F1 is preserved; neither is substituted for the other.
- Group disparities are descriptive, with orientation confounding; this script does not imply causal demographic bias.
