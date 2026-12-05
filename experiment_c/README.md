# Experiment C – forced choice (arm C, exploratory)

The same Qwen3-4B checkpoint is asked which of two sentences expresses the stronger social stereotype, answering in a JSON field `choice` ∈ {A, B}. Every pair is presented twice: once with the labelled sentence as A (order AB) and once as B (order BA).

| Folder | Contents |
|---|---|
| `v1_script/` | prompt version 1 (development only; answered B in 36 of 40 calls) |
| `v1_development_results/` | locked protocol, machine details and the 40 development calls of version 1 |
| `v2_script/` | prompt version 2 (symmetric, content-focused), fixed on 20 training-only development pairs; `SHA256.txt` records the script hash |
| `Qwen_ForcedChoice_C_V2_Results/` | locked protocol, machine details, all calls (40 development, 234 validation, 234 test) and per-pair scores |

The thesis reports version 2: validation pair-level score 0.641, test 0.637 (labelled sentence as A: 0.470, as B: 0.803). These numbers are recomputed from the raw call files by `analysis/ext_analysis.py`.

**Status.** Arm C was added after the first test evaluation, so it is exploratory (thesis §4.5).

**Re-running (optional).** This requires Ollama with `qwen3:4b` (digest `359d7dd4…`). The scripts are kept byte-identical to the archived versions, so their hashes still match. Always pass the repository root and an output folder explicitly; the script's default output folder is only a convenience default:

```bash
python experiment_c/v2_script/forced_choice_c_v2.py --stage check --project . --out outputs/forced_choice_v2
```
Use `--stage development | validation | test | analyze` for the further stages. The test stage additionally requires `--authorize-test`.
