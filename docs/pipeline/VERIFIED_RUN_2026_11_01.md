# Verificatie op actuele commit `ab59088` — 1 november 2026

Dit document **actualiseert** de oudere logs van 31 oktober; die oudere logs blijven als historische mijlpalen staan. Git-commit `ab59088` is de door de gebruiker getoonde twaalfde lokale commit.

## Windows — afzonderlijke lokale Git-kloon en schone venv

De gebruiker demonstreerde `git pull --ff-only` naar `ab59088` met schone werkboom. De afzonderlijke, eerder vanaf nul geïnstalleerde Python 3.13-omgeving voerde **27/27 tests succesvol uit** (`Ran 27 tests in 31.605s`, `OK`). De geïntegreerde archive-run verwerkte **778/778** paren (`status: COMPLETED`, `qwen_inference_executed: false`). Dit is geen tweede hardwareplatform of onafhankelijke derde partij.

| Eindmodel | Test macro-F1 | Tie-aware pair-ranking | Strict-win-rate | Gelijke paren |
|---|---:|---:|---:|---:|
| TF-IDF word paired + LR | 0.7604037153514225 | 0.7606837606837606 | 0.7264957264957265 | 8 |
| TF-IDF char paired + LR | 0.7905944662587892 | 0.7905982905982906 | 0.7863247863247863 | 1 |
| Qwen direct + LR | 0.5006255059239091 | 0.5128205128205128 | 0.08547008547008547 | 100 |
| Qwen decomposed + RF | 0.49144370377134505 | 0.5 | 0.08547008547008547 | 97 |

De macro-F1 is identiek aan de resultaten van vóór de tie-correctie. Eerdere outputs zijn niet veranderd; `pair_ranking_strict_win_rate` bewaart de oude definitie. Zie `PAIR_RANKING_METRIC_CORRECTION.md`.

## Afzonderlijke datapakket-audit

`Sprint6_Data_Evidence.zip` is op 1 november 2026 door de assistent byte-voor-byte geopend en gecontroleerd. Zie `DATA_EVIDENCE_AUDIT_2026_11_01.md` voor aantallen, hashes en herkomst. In een additionele Linux-sandbox met **Python 3.13.5** en niet-identieke dependencyversies waren dezelfde 27 tests `OK`, `validate_base: PASS`, AB/BA-feature-replay `PASS` voor 544/117/117 paren en opgeslagen testmetric-verificatie `PASS`. Dit is aanvullend auditbewijs, geen vervanging voor de Windows-runtime.

## Reproduceerbaarheidsgrenzen

- Ondersteunde **offline** pipeline en opgeslagen Qwen-responses: gereproduceerd.
- Exacte oorspronkelijke volledige Ollama-request-template, alle historische training-grid-scripts en volledig nieuwe live-Qwen-analyse: **niet** herleid of bewezen.
- Historische bootstrap-randomstream en exacte transitieve dependencyversies: niet volledig gearchiveerd.
- Verdeel data alleen geautoriseerd; crowd-sourced stereotyperende zinnen en historische private annotaties kunnen gevoelig zijn.
