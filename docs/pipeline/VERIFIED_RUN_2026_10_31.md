# Gecontroleerde reproductieruns — 31 oktober 2026

## A. Assistent-sandbox (eerder bewijs)

De vroege, gereconstrueerde `cli.py`-modules zijn in een Linux Python 3.13-omgeving getest op de oorspronkelijke onderzoeksartefacten uit `Thesis.zip`. Die run is **niet** dezelfde omgeving als de Windows-computer van de gebruiker en bewijst geen historisch originele Ollama-inferentie.

## B. Gebruikers-Windows — originele projectmap

- Windows / Python 3.13.14; directe versies: NumPy 2.4.2, pandas 3.0.0, SciPy 1.17.1, scikit-learn 1.8.0. Testoutput: **19/19 OK**.
- `python -m thesis_repro.sprint_analysis`: `PASS`, 9 Qwen, 6 pair-relative, 2 masking, 2 Sprint 4, 36 Sprint 5 orientation groepen, 3 tie counts.
- `python -m thesis_repro.sprint5_bootstrap`: `PASS`, 48 subgroup-CI-rijen, 24 gap-CI-rijen, 8 orientation-gap-CI-rijen.
- Bootstrap: grootste absolute intervaleindpuntverschil = 0,0128205 (subgroup), 0,0128205 (group gap), 0,0104167 (orientation gap); historische RNG-code onbekend.
- Git `main` werd op die computer bevestigd met **7 echte commits** t/m `5638e78`.

## C. Nieuwe lokale Git-kloon, nieuwe venv, zelfde Windows-computer

De gebruiker heeft de map `Sprint6_External_Test` gemaakt met `git clone .`, het aparte data-ZIP uitgepakt, een **nieuwe Python 3.13-venv** geïnstalleerd en alle opdrachten opnieuw uitgevoerd:

1. `unittest discover -s tests -v`: `Ran 19 tests`, `OK`.
2. `thesis_repro.cli all-offline`: `SUCCESS`, dataset 778 (544/117/117), geverifieerde originele bron/split/feature/prompt-hashes, AB/BA reconstructie voor alle drie splits, de vier finale modellen met **nul verschillende labels**, 10 word+char CV-refits met **nul verschillende labels**.
3. `thesis_repro.sprint_analysis`: `"status": "PASS"`.
4. `thesis_repro.sprint5_bootstrap`: `"status": "PASS"`, identieke aantallen en intervalverschillen als oorspronkelijke projectmap.

Gecontroleerde testset-score uit CLI-output:

| Model | Test Macro-F1 | AUC |
|---|---:|---:|
| Word paired TF-IDF + LR | 0.760404 | 0.837680 |
| Char paired TF-IDF + LR | 0.790594 | 0.867448 |
| Qwen direct + LR | 0.500626 | 0.502849 |
| Qwen decomposed + Random Forest | 0.491444 | 0.485098 |

Dit bewijs is ontleend aan de **geplakte terminaluitvoer van de gebruiker**, niet een zelf uitgevoerde tweede-machine-test. Dezelfde computer met een schone lokale kloon is een waardevolle externe installatiesimulatie, geen onafhankelijke replicatie door een andere onderzoeker.

## D. Overdrachtspakket en controle

`Sprint6_Data_Evidence.zip`: **857** bestanden, **5.091.616** ongecomprimeerde bytes, **1.157.008** ZIP-bytes, ZIP-integriteit `OK`. SHA-256 `D351ECB6BDD95D8684EA62F8758C471FA8CA0ACB09DF11C5D676F4FC0828B665`. Data bevat naast de publieke CrowS-Pairs-CSV ook niet-automatisch vrijgegeven onderzoeksartefacten; deel het volledige pakket **niet automatisch publiek**.

## E. Afbakening

- **Wel bewezen:** ondersteunde offline reproductie/refits, een nieuwe lokale installatie, gecontroleerde code-versies, metric-replay, onafhankelijke bootstrap.
- **Niet bewezen:** historische broncode-identiteit, volledige originele hyperparameterruns, exacte historische Ollama-requestopbouw of volledige Qwen-modelgeneratie, originele bootstrap-RNG, andere-machine/onafhankelijke onderzoeker, volledig deterministische transitive packages.

## Final end-to-end validation — 31 October 2026

- External clone successfully updated to commit 93adb5d.
- Clean Windows environment: 23/23 automated tests passed.
- Complete archive-mode pipeline: 778/778 pairs processed.
- Four final models reproduced the archived Macro-F1 scores.
- Live Ollama Qwen3:4b inference succeeded for one pair.
- Live resume succeeded, increasing completion to 3/778 pairs.
- Historical JSON schema SHA-256 matches the reconstruction under default-spaced sorted JSON; original request template remains unknown.
- Full 778-pair live inference has not been executed.
- Exact historical Qwen reproducibility is therefore not claimed.

## Addendum — gebruikers-Windows op basiscommit `f281074` (31 oktober 2026)

Dit is later bewijs dan de historische 19/19- en 23/23-mijlpalen hierboven. De gebruiker toonde in PowerShell:

- Git-kloon `Sprint6_External_Test` via `git pull --ff-only` bijgewerkt naar `f281074`; werkboom na de controles zonder wijzigingen.
- Nieuwe aparte Python 3.13-venv `Sprint6_Clean_Env_f281074` aangemaakt en alle gepinde directe packages plus `thesis-repro==0.1.0` geïnstalleerd.
- **`Ran 25 tests in 23.967s`, `OK`** in deze schone omgeving.
- `thesis_repro.end_to_end --mode archive --output .\outputs\clean_env_archive_verify_f281074`: `COMPLETED`, **778/778** paren, `qwen_inference_executed: false`.
- Vier macro-F1-scores: **0.7604037153514225**, **0.7905944662587892**, **0.5006255059239091** en **0.49144370377134505**.

**Ontdekte evaluatiemetriek-inconsistentie:** In deze basisrun telt de geïntegreerde `pair_ranking_accuracy` gelijke voorspelde scores als 0, terwijl Sprint 3–5 half-credit gebruiken. De basisrun-output blijft historisch bewijsmateriaal. In de opvolgende codepatch wordt tie-aware ranking geïmplementeerd en de strict-win-rate apart bewaard. De gewijzigde code moet nog op gebruikers-Windows worden getest en in een aparte Git-commit vastgelegd. Zie `PAIR_RANKING_METRIC_CORRECTION.md`. Een volledige 778-pair live-Qwen-run is niet uitgevoerd.

## Later bewijs — 1 november 2026

De verouderde hierboven genoemde open acties zijn inmiddels uitgevoerd op commit `ab59088`: 27/27 tests Windows, archiefpipeline 778/778 en gecorrigeerde pair-ranking. Zie `VERIFIED_RUN_2026_11_01.md` en `DATA_EVIDENCE_AUDIT_2026_11_01.md`.
