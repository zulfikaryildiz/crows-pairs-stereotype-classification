# Sprint 5 bootstrap reproducibility — independent reconstruction

## Use

From the `Sprint6_Codebase_v1` project directory on Windows, after installing the editable Python project:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m thesis_repro.sprint5_bootstrap
```

The second command writes `outputs/bootstrap/sprint5_bootstrap_replay.json` and leaves historical evidence unchanged. It does **not** use Ollama or retrain classifiers.

## Verified approach

- The **cluster** being sampled is the original CrowS-Pairs *pair*, with its two sentences (`target=1` more stereotypical, `target=0` less stereotypical). This is crucial: independent sentence resampling would underestimate or distort uncertainty.
- Metrics are macro-F1, false-positive rate, false-negative rate, and pair-ranking credit (1 for correct margin, 0.5 for tie, 0 otherwise).
- Subgroup intervals: gender (39 test pairs) and race-color (78), across the six archived frozen-test model families, with **5,000** independent pair-cluster resamples in each group. Race-minus-gender gaps use resamples from each of the two groups.
- Orientation intervals: stereotype-oriented (96 test pairs) versus antistereotype-oriented (21), for the frozen word and character paired LR models, with **10,000** resamples per orientation.
- Two-sided 95% **percentile** confidence intervals computed from the 2.5th and 97.5th bootstrap quantiles. Independently seeded deterministic NumPy random streams based on SHA-256 of subgroup identity and base seed 42.
- Exact point estimates are compared with archived tables. New interval endpoints are **reported alongside** historical intervals. Because the original bootstrap source and random-stream state are not archived, exact interval endpoint identity is neither expected nor claimed. Large deviations warrant inspection; do not silently substitute these values for the numbers previously published.

## Interpretation & limitations

These are exploratory, post-test, within-sample comparisons conditional on saved predictions, not an externally validated proof of demographic discrimination, causal model behavior or deployment fairness. The original orientation-based analysis is confounded by demographic subgroup composition; the original dataset is small in some cells. Fixed-model pair bootstrap does not account for variability caused by retraining or upstream LLM extraction. No post-test model selection was performed.

## Git

Only stage these three new files. `data/`, `.venv/` and `outputs/` remain excluded from Git. Keep the independent raw-data distribution / licensing question open.

## Independent local verification (2026-10-31)

This reconstructed bootstrap module was run against the frozen `Sprint6_Codebase_v1` research archive. All **19/19** project tests passed in the audit environment. The point estimates matched every corresponding archived table. The largest absolute difference between the independently resampled and archived interval endpoints was **0.012821** for subgroup intervals, **0.012821** for race-minus-gender gap intervals, and **0.010417** for orientation-gap intervals. This result supports methodological compatibility but cannot establish identical historical RNG streams or code identity. Verification on another computer remains a separate acceptance criterion.
