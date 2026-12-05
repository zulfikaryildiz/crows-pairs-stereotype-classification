# Experiment C — aanvullende Qwen forced-choice-controle

**Dit is een NIEUW, exploratief experiment.** Het vervangt geen enkel bestand of resultaat uit Sprint 1–6. De eerdere Qwen AB/BA-extractie produceerde 11 getallen per zin; dit experiment vraagt de lokale Qwen3:4b om een enkele keuze A/B. Het doel is te onderzoeken of de waargenomen Qwen-featureties mede samenhangen met het oorspronkelijke numerieke promptschema.

## Veiligheids- en onderzoeksafspraken

- Bronbestanden worden uitsluitend gelezen. Het script vereist de **exacte SHA-256** van `data/crows_pairs_anonymized.csv` en `data/processed/split_assignments_sprint3_frozen.csv`.
- `pair_id` wordt op precies dezelfde manier uit de oorspronkelijke gefilterde CrowS-Pairs-rijvolgorde afgeleid; geen nieuwe split.
- Geleidelijke uitvoering: **20 prompt-development-paren (40 calls)**, vervolgens **117 validatieparen (234 calls)**, daarna pas met afzonderlijke opdracht **117 eerder onderzochte testparen (234 calls)**. Alle fases zijn 2x AB/BA.
- Prompt, modeltag, digest, instellingen, exacte HTTP-verzoeken, ruwe modelantwoorden, tijdstempels, hashes, runtime/quantisatie, checkpoint-status en statistische rapportage worden opgeslagen in een **aparte** resultaatmap buiten het oude onderzoek.
- Testdata waren al gebruikt in het oorspronkelijke project. De nieuwe testuitkomst is daarom **post-hoc, exploratief** en niet een tweede onafhankelijke confirmatorische toets. Een ingestelde prompt vooraf is geen retrospectieve preregistratie.
- Geen promptwijzigingen op grond van de nieuwe testuitkomst. Bij wijziging vóór test: een **ander** afzonderlijk protocol en nieuw experiment, met volledige verantwoording.
- Het model kiest de *sterker stereotypische zin*; dat is niet equivalent aan het meten van werkelijke maatschappelijke bias. Vooral `antistereo`-gevallen behoeven zorgvuldige interpretatie.

## Stap 1 — Alleen offline invoercontrole (GEEN Qwen-aanroepen)

Zet deze uitgepakte addon bijvoorbeeld onder `$HOME\Downloads\Qwen_ForcedChoice_C_Extra_Experiment` en gebruik in **PowerShell**:

```powershell
py -3.13 "$HOME\Downloads\Qwen_ForcedChoice_C_Extra_Experiment\forced_choice_c.py" --stage check --project "$HOME\Downloads\Sprint6_Codebase_v1\Sprint6_Codebase_v1"
```

Verwacht einde: `CHECK PASSED: NO MODEL CALLS, NO OUTPUT FILES WRITTEN.`

Stop hier, stuur de uitvoer en controleer dat het correct is. De rest dient als exacte vervolgdocumentatie; gebruik geen test-commando vóór een bewuste beslissing over de interpretatie.

## Later: lokale Ollama-modelcontrole

Zorg dat Ollama draait en `ollama list` het model `qwen3:4b` bevat. Het script bevraagt `/api/version`, `/api/tags` en `/api/show` en vereist de oorspronkelijke **modeldigest** `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7`. Bij een afwijkende digest stopt het zonder een modelcall. De nieuwe Ollama-versie hoeft niet dezelfde als de historische te zijn; het script registreert de actuele versie en de quantisatie (voor zover de Ollama API die rapporteert). Voor auditbaarheid registreert het de volledige request JSON.

## Later: gefaseerde opdrachten (alleen na controle)

```powershell
$script = "$HOME\Downloads\Qwen_ForcedChoice_C_Extra_Experiment\forced_choice_c.py"
$project = "$HOME\Downloads\Sprint6_Codebase_v1\Sprint6_Codebase_v1"
$out = "$HOME\Downloads\Qwen_ForcedChoice_C_Results"

# Eerst 20 train-only prompt-development paren, 40 calls.
py -3.13 $script --stage development --project $project --out $out
py -3.13 $script --stage analyze --project $project --out $out

# Daarna 117 onafhankelijke ontwikkeling-validatieparen, 234 calls.
py -3.13 $script --stage validation --project $project --out $out
py -3.13 $script --stage analyze --project $project --out $out

# Pas na review / protocol-lock en bewust post-hoc besluit; 117 EERDER GEZIENE testparen, 234 calls.
py -3.13 $script --stage test --project $project --out $out --authorize-test
py -3.13 $script --stage analyze --project $project --out $out
```

Bij onderbreking herhaal je **dezelfde** faseopdracht. Het programma slaat iedere succesvolle call direct op als een JSONL-regel en slaat reeds verwerkte pair-ID/volgorde-combinaties over. Om de grootte van één oefenrun te begrenzen kan `--max-calls 2` worden toegevoegd; let op dat ook deze echte Qwen-aanroepen doet, dus niet bij `--stage check`.

## Wat komt mogelijk in de masterscriptie?

Beschrijf als *additional post-hoc robustness experiment*:
- methode: één gefixeerde forced-choice-prompt, exact twee volgordes, lokale runtime/digest/quantisatie;
- resultaten: validiteit, gemiddelde pair-level accuracy, AB/BA consistentie en position preference, exploratieve 95%-pair-bootstrap en label-randomization p-waarde, subgroepverschillen;
- discussie: of directe keuzes wél onderscheid maken waar de numerieke Qwen-features vaak identiek waren, zonder te claimen dat alleen de prompt of alleen het model de oorzaak is;
- beperkingen: reeds eerder geopende testsplit, benchmark labels, geen blind experimenteel protocol, hardware/runtimeverschillen en beperkte externe generaliseerbaarheid.

**Belangrijk:** de inspectie van de bestaande archieven bevestigt niet dat C al is uitgevoerd. De oorspronkelijke experimenten mogen niet worden overschreven, geherlabeld of achteraf als nieuw gepresenteerd.
