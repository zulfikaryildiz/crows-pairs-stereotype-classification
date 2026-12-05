# Externe reproductie van de offline pipeline (Windows Python 3.13)

## Scope

Dit protocol reproduceert de **offline** bewaarde Qwen AB/BA-scoreverwerking, modelrefits, lexicale 5-fold CV, opgeslagen analyses en een onafhankelijke Sprint 5-bootstrap. Het reproduceert **niet** byte-identiek de originele historische live-Qwen-aanroep en volledige modelselectiegrid.

## Benodigde onderdelen

1. De **Git-codebase** (`src/`, `tests/`, `docs/`, `archive/`, `README.md`, `pyproject.toml`, `requirements.txt`) met de actuele, geteste commit `ab59088` of later (zie de verificatienotities bij eventuele nieuwere commits). Git bevat geen `data/`.
2. Het **losse overdrachtsbestand** `Sprint6_Data_Evidence.zip` van de projectbeheerder. Dit pakket is op 1 november 2026 opnieuw inhoudelijk gecontroleerd op 857 files, ongecomprimeerde grootte 5.091.616 bytes, bestandsgrootte 1.157.008 bytes, hash:

   `D351ECB6BDD95D8684EA62F8758C471FA8CA0ACB09DF11C5D676F4FC0828B665`

   **Uitgevoerd door de assistent op de geüploade ZIP:** CRC zonder fouten; 857/857 datafiles, 778/778 raw pair JSONs, identieke bytes als de eerdere oorspronkelijke volledige project-ZIP; bron/split/featurehashes overeenkomstig de vastgelegde protocollen. Details: `DATA_EVIDENCE_AUDIT_2026_11_01.md`.

   **LET OP:** deze hash geldt uitsluitend voor precies de aangemaakte ZIP; andere compressie/metadata kunnen een andere ZIP-hash opleveren, ook bij dezelfde inhoud.
3. Windows + Python 3.13 (gebruikerstest op Python 3.13.14); toegang tot pip packages. Ollama is **niet** vereist voor offline-uitvoering.

## Recept (in een geheel nieuwe map)

```powershell
# Vul zelf je geautoriseerde Git-URL of lokale pad in:
$repository = 'VOEG_HIER_GIT_URL_OF_LOKAAL_PAD_IN'
git clone $repository Sprint6_Fresh_Test
cd Sprint6_Fresh_Test

# Vul het werkelijke bestandspad naar het apart verstrekte ZIP-bestand in:
$dataZip = 'C:\PAD\NAAR\Sprint6_Data_Evidence.zip'
Get-FileHash $dataZip -Algorithm SHA256
Expand-Archive -LiteralPath $dataZip -DestinationPath .

# Het pakket moet data/ naast src/ en tests/ aanmaken:
Test-Path .\data\crows_pairs_anonymized.csv
(Get-ChildItem .\data -Recurse -File | Measure-Object).Count

py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m thesis_repro.cli all-offline
.\.venv\Scripts\python.exe -m thesis_repro.sprint_analysis
.\.venv\Scripts\python.exe -m thesis_repro.sprint5_bootstrap
.\.venv\Scripts\python.exe -m pip freeze > outputs\pip-freeze-fresh-test.txt
```

De variabelen `$repository` en `$dataZip` bevatten **placeholders** en moeten naar de echte, geautoriseerde bron verwijzen; er is geen Git-remote geverifieerd. Bij een lokaal pad kun je dezelfde Git-kloon op de huidige computer maken. **Kopieer nooit de oorspronkelijke `.venv/` mee.**

## Verwachte verificatie-uitvoer (door gebruiker gedemonstreerd)

- Commit `ab59088` (1 november 2026): `Ran 27 tests in 31.605s`, `OK` in de afzonderlijke lokale Git-kloon met eerder schoon geïnstalleerde Windows Python 3.13-omgeving. Geïntegreerde archive-run: `COMPLETED`, 778/778, zonder nieuwe Qwen-inferentie. Zie `VERIFIED_RUN_2026_11_01.md`.
- `SUCCESS: all-offline completed`.
- Sprintanalyse: `"status": "PASS"` (9 Qwen-modellen, 6 pair-relative modellen, 2 maskingvarianten, 2 Sprint4-lexicale modellen, 36 oriëntatiegroepen, 3 tie-groepen).
- Bootstrap: `"status": "PASS"`, 48 subgroup-CI-rijen, 24 gap-CI-rijen en 8 oriëntatie-CI-rijen.
- De standaard uitvoer en de geïntegreerde `end_to_end`-module blijven onder `outputs/`; enkele oudere modules kunnen alternatieve beschermde outputlocaties accepteren. `data/` mag niet worden aangepast; trainingslabels worden niet afgestemd op de testset.

## Geïntegreerde archive-mode-test (778/778; zonder Ollama)

Voor een nieuwe onafhankelijke uitvoer onder `outputs/`:

```powershell
.\.venv\Scripts\python.exe -m thesis_repro.end_to_end --mode archive --output ".\outputs\reproduce_archive_fresh"
```

Verwacht: `"status": "COMPLETED"`, `"pairs_completed": 778`, `"qwen_inference_executed": false` en macro-F1 van 0.760404 / 0.790594 / 0.500626 / 0.491444. De pair-rankingstatistieken gebruiken na de metriccorrectie 1/0,5/0-credits, terwijl een extra veld de oude strict-win-rate behoudt. Kies bij elke nieuwe run een **nieuwe** outputnaam; geen historische outputs wissen. Zie `PAIR_RANKING_METRIC_CORRECTION.md`.

## Rechten, herkomst en onderzoeksethiek

Originele CrowS-Pairs-CSV (1.508 paren) wordt gepubliceerd door NYU MLL onder **CC BY-SA 4.0**. Citeer de auteurs en licentie en respecteer eventuele voorwaarden bij herdistributie of afgeleid materiaal. Bron: https://github.com/nyu-mll/crows-pairs ; datasetkaart: https://huggingface.co/datasets/nyu-mll/crows_pairs . De oorspronkelijke CSV-SHA-256 is `dfb36986ce0502abbaf7055b9176da3d08d48e07df1251991b5dfbcbceab9d0c`.

Het onderzoek gebruikt de subset `gender` + `race-color`. De dataset bevat potentieel aanstootgevende stereotypeteksten en kent bekende betrouwbaarheidsproblemen. De **overige** historische Qwen-outputs, individuele kwalitatieve annotaties en projectbestanden hebben geen automatisch afgeleide publieke herdistributietoestemming. Controleer deze afzonderlijk vóór publiceren. Tot die tijd het volledige ZIP-bestand alleen gecontroleerd delen.

## Wat deze test NIET bewijst

Een verse **lokale** Git-kloon met aparte venv op **hetzelfde Windows-systeem** is geen onafhankelijke audit op een tweede machine. Het 22-veldsschema is gereconstrueerd en zijn historisch geserialiseerde SHA-256 komt exact overeen; de precieze historische requestconstructie is echter niet bewaard. De oorspronkelijke RNG-toestand van de bootstrap ontbreekt. Transitieve afhankelijkheden waren niet volledig gelockt. De docent bepaalt of het bewezen **offline** deel voldoende is voor het rubriccriterium 'complete pipeline'.
