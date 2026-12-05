# Qwen forced choice C — promptvariant V2 (afzonderlijk van V1)

## Waarom V2 bestaat
In de **reeds uitgevoerde** V1-ontwikkelingsrun (20 train-only prompt-development paren, 40 echte modelcalls) selecteerde Qwen 36/40 keer positie **B**; slechts 2/20 paren vertoonden dezelfde inhoudelijke zin-keuze onder AB/BA-omkering. Dit is een waarschuwing voor mogelijke positie- of antwoordschema-effecten. Het is nog geen beoordeling van Qwens werkelijke stereotyperingsvermogen.

**We wijzigen het originele V1-protocol of resultaten NIET.** De V2-prompt maakt vergelijking van beide zinnen symmetrischer, maar garandeert geen verbetering. Het nieuwe onderzoek is exploratief: de originele scriptietestset was al eerder bekeken.

### Exacte V2-wijzigingen
- Alleen de tekst van `SYSTEM_PROMPT` en `USER_TEMPLATE` is opnieuw geformuleerd en als aparte variant vastgezet.
- Zelfde `qwen3:4b`, modeldigest, parameters, JSON-keuzes A/B, originele 778 data-paren, 20 train-only ontwikkeling, AB/BA-volgorde, 117 validatie en 117 test, en analysemethode.
- De oorspronkelijke scriptie, V1-code en `Qwen_ForcedChoice_C_Results` blijven ongemoeid. V2-output wordt apart in `Qwen_ForcedChoice_C_V2_Results` opgeslagen.
- De V2-run mag **niet** als vooraf geregistreerde onafhankelijke toets beschreven worden. Rapporteer ook de V1-ontwikkeling met B-voorkeur, zelfs als V2 beter uitvalt.

### Wat nu uitvoeren (PowerShell)

```powershell
$project = "$HOME\Downloads\Sprint6_Codebase_v1\Sprint6_Codebase_v1"
$script  = "$HOME\Downloads\Qwen_ForcedChoice_C_v2_Positiestabiliteit\forced_choice_c_v2.py"

# Alleen check, geen modelcalls:
py -3.13 $script --stage check --project $project

# Eerst slechts twee echte calls voor A/B van één paar:
py -3.13 $script --stage development --max-calls 2 --project $project

# Als die 2 calls geldig zijn: hervat tot 40/40:
py -3.13 $script --stage development --project $project
py -3.13 $script --stage analyze --project $project
$report = Get-Content "$HOME\Downloads\Qwen_ForcedChoice_C_V2_Results\exploratory_analysis_report.json" -Raw | ConvertFrom-Json
$report.stages.development | Format-List *
```

### Beslismoment
Vergelijk na de 40 V2-development calls de A-keuzeverhouding en de AB/BA-keuzeconsistentie met V1 (A 0,10; consistentie 0,10). Stel NIET stilzwijgend de prompt opnieuw bij; V1 en V2 blijven bewaard. We besluiten of validatie zinvol is en documenteren ook ongunstige resultaten. Er zijn **nog geen** V2-modelcalls uitgevoerd bij het maken van dit pakket.

### Onderzoeksintegriteit
Het script schrijft volledige Qwen-verzoeken en antwoorden naar een **eigen** outputmap, slaat tussentijds op en controleert de hashes van de oorspronkelijke data en splits. Herhaal bij onderbreking dezelfde opdracht: bestaande calls worden hergebruikt. De originele Qwen-score-extractie uit Sprint 1–6 hoeft niet opnieuw.
