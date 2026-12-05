# Codewalkthrough en verdedigingsnotities — Sprint 6

**Onderzoeksvraag in code:** kunnen bewaarde Qwen3:4b-scorefeatures en paired lexicale modellen onderscheid maken tussen meer en minder stereotiepe zinnen uit de CrowS-Pairs-subset voor `gender` en `race-color`? Een hoge classifier-F1 betekent niet automatisch dat het model 'geen bias' heeft; methodologische interpretatie blijft noodzakelijk.

## Technische rondleiding — waar dient welke code voor?

**1. Brondata en vaste splits — `src/thesis_repro/cli.py`: `load_source`, `load_frozen`, `validate_base`.**

- Original CSV bevat 1.508 zinsparen; selectie op `gender` en `race-color` levert **778** paren. Bestaande `pair_id` en `split_assignments_sprint3_frozen.csv` bepalen de samenstelling (**544 train / 117 validation / 117 test**).
- Splits gebeuren per **paar**, niet per zin: beide sentences blijven in dezelfde partition; anders ontstaat kunstmatige datalekken door bijna identieke teksten.
- SHA-256 van bronbestand, split en features worden met het bevroren protocol vergeleken; prompt CRLF→LF wordt bewust gecanonicaliseerd voor de historische hash. Bevroren Qwen-model/digest/opties worden gecontroleerd.
- CV: vijf validatiefolds bevatten **524** van de trainingsparen, 20 paren zijn train-only voor promptontwikkeling. Niet achteraf aanpassen.

**2. Originele opgeslagen Qwen-antwoorden → scores — `cli.py`: `reconstruct_features` en `live_extract.py`.**

- De originele, reeds opgeslagen Qwen3:4b AB/BA-pair-antwoorden hebben **22 cijfers per oriëntatie**, elf features voor A en elf voor B.
- Beide zinsvolgordes worden verwerkt: score voor `sent_more` = `(AB.A + BA.B)/2`; voor `sent_less` = `(AB.B + BA.A)/2`, apart voor elk van de elf kenmerken. Daarna vergelijkt de code de afgeleide waarden met historische CSV-rijen op precisie `1e-12`.
- `live_extract.py` is **nieuw gereconstrueerde** live-code, standaard `DRY_RUN`; de 22-veldsschemahash is intussen exact gematcht, maar de historische Ollama-requestconstructie en volledige live-uitvoer zijn niet bewezen byte-identiek. De 22 feature-veldnamen zitten in de code; ontbreken/niet-finite/buiten-[0,1] scores worden geweigerd. Labels worden niet aan Qwen doorgegeven.

**3. Lexicale models — `cli.py`: `text_refit`.**

- Woord-TF-IDF 1–2-grams en character-`char_wb` 3–5-grams worden uitsluitend op de fit-splits geleerd.
- Voor elk paar wordt `delta = tfidf(sent_more) - tfidf(sent_less)` berekend. Een voorbeeld voor `target=1` is `delta`, het gespiegeld voorbeeld voor `target=0` is `-delta`. Logistic Regression leert welke kant van het paar het sterkere stereotypische signaal oplevert.
- Bij eindtest: **661** train+validatieparen fitten; **117** testparen alleen evalueren. In de 5-fold CV wordt telkens de bedoelde fold apart gehouden. Elke textfit wordt met opgeslagen voorspellingen vergeleken; **0 labelafwijkingen** in de gebruikerstest.
- Belangrijk: het `char`-model heeft op de opgeslagen testset hogere F1 (0,790594) dan `word` (0,760404), maar dit rechtvaardigt **geen retrospectieve** herselectie van de oorspronkelijke primaire methode.

**4. Qwen-supervised modellen — `cli.py`: `qwen_refit`.**

- De **opgeslagen** Qwen-features zijn input, niet live inference. Directe Qwen-features worden met `StandardScaler` op train+validatie gestandaardiseerd en met Logistic Regression geleerd. De gedecomposeerde features gaan naar Random Forest.
- Beide modellen maken opnieuw dezelfde testclassificaties als het archief (**0 afwijkingen**), met Macro-F1 0,500626 en 0,491444. Voldoet voor **offline finale modelrefit**, niet voor oorspronkelijke modelgrid-/hyperparametergeschiedenis.

**5. Statistische analyse — `sprint_analysis.py`.**

- Berekent Sprint 3 Qwen-, pair-relative-, masking- en CV-metrics uit gearchiveerde voorspellingen; Sprint 4 fases en ties; Sprint 5 macro-F1, FPR, FNR, pair-ranking en oriëntatie-/subgroepverschillen.
- Alle analyses worden afgezet tegen bewaarde tabellen, zonder modelselectie, testset-tuning of archiefoverschrijving. Een **metric replay** is niet hetzelfde als opnieuw training uitvoeren.

**6. Bootstrap — `sprint5_bootstrap.py`.**

- Resamplingeenheid is het **volledige paar** met twee zinnen (pair-cluster), zodat de correlatie tussen partnerzinnen behouden blijft. De subset- en oriëntatieanalyses gebruiken 5.000 / 10.000 resamples en 95%-percentiel-CI.
- Nieuwe seeds worden deterministisch afgeleid uit SHA-256-identiteiten met basis 42. Oude RNG-code/state is niet beschikbaar, dus de eindpunten van confidence intervals hoeven niet exact gelijk te zijn. In de getoonde Windows-run is het grootste absolute interval-eindpuntverschil circa 0,012821.
- Deze descriptieve CI's bewijzen geen causaliteit, fairness bij deployment, of variatie bij hertrainen van het model.

**7. Tests/omgeving/archief — `tests/`, `requirements.txt`, `docs/`, `.gitignore`.**

- Op Windows zijn **27/27 tests** bevestigd (commit `ab59088`), in een aparte Git-kloon met schone Python 3.13-venv, inclusief de twee pair-rankingcorrectietests. De tests dekken dataintegriteit, outputcontract, feature-averaging en bescherming van archiefdata.
- Python 3.13, direct dependencies gepind, exacte Qwen-digest bekend; **niet** alle transitive dependencies of oorspronkelijk historische Python-omgeving gegarandeerd. `data/`, `outputs/`, `.venv/` en data-ZIP staan niet in Git.
- 12 lokale Git-commits t/m `ab59088` zijn bewezen versiegeschiedenis van de **reconstructie** (geen gefabriceerde historische commits); de metriccorrectie is vastgelegd.

## De zeven docentencriteria (onderbouwde zelfbeoordeling)

1. **Structuur:** sterk; overzichtelijk src/tests/docs/archive/data/outputs, met rol per module.
2. **Leesbaar voor een buitenstaander:** sterk gedocumenteerd maar nog geen onafhankelijke lezer/peer-review.
3. **Hele pipeline van begin tot eind:** de complete **offline** codepad werkt; **historisch raw-to-live** en alle oorspronkelijke experimenten zijn niet integraal bewezen.
4. **Reproduceerbare resultaten:** sterk voor vaste features, vier eindmodellen, tien lexicale CV-folds, metrics en bootstrapbenadering; niet voor exacte historische Qwen-requestconstructie/uitvoer of oorspronkelijke bootstrap-RNG.
5. **Dependency/seed/data:** sterke hashes en directe pins, dataoverdracht; volledig transitief lockfile en andere-machine-test nog open.
6. **Git:** 12 lokale commits t/m `ab59088` bevestigd; een gehoste remote/backup is nog niet aangetoond.
7. **Technische onderbouwing:** dit document bereidt de verdediging voor; docent moet de feitelijke uitleg nog beoordelen.

## Korte antwoorden op mogelijke vragen van de docent

**Waarom paar- en geen zin-splits?** De twee versies verschillen minimaal; verdeling over train/test zou een bijna-duplicaatlek veroorzaken. Daarom `pair_id`-niveau.

**Waarom macro-F1?** Twee targetklassen krijgen evenveel gewicht; voorkomt dat de grootste klasse de prestatie domineert. ROC AUC en pair-ranking geven aanvullende informatie.

**Waarom TF-IDF verschil?** De onderzoekseenheid is de relatieve keuze tussen bijna identieke zinnen; het vectorverschil operationaliseert die richting direct.

**Waarom AB/BA?** Twee promptvolgordes beperken volgordegevoeligheid, door scores terug te mappen naar de juiste zin en te middelen. Het garandeert niet dat alle position bias is verdwenen.

**Waarom seed=42?** Vastleggen van een pseudo-toevallige starttoestand helpt reproduceerbaarheid, maar garandeert geen identieke LLM-generatie tussen verschillende hardware/runtime-builds.

**Waarom StandardScaler voor Qwen-LR?** De numerieke features worden op de ontwikkelset op vergelijkbare schaal gezet; de testset wordt alleen getransformeerd, niet gebruikt om schaalparameters te leren.

**Waarom `char` niet alsnog hoofdmethode noemen?** Modelkeuze hoort bij het vooraf bevroren validatieprotocol. Testsetprestaties zijn voor evaluatie, niet voor achteraf optimaliseren.

**Wat betekent een Qwen-F1 rond 0,5?** De bevroren numerieke descriptors gaven weinig onderscheidend signaal voor dit supervised paarprobleem. Dat is geen bewijs dat alle toepassingen of versies van Qwen onbevooroordeeld zijn.

**Is de bootstrap exact?** Nee. Puntwaarden matchen, de onafhankelijke 95%-intervallen liggen nabij historische maar de oorspronkelijke RNG-toestand ontbreekt.

**Is de hele historische pipeline gereproduceerd?** Nee: dit is een reproduceerbare **offline** reconstructie vanaf eerder opgeslagen Qwen-antwoorden, met expliciet ontbrekende historische oorspronkelijke request-/trainingsscripts, ondanks de inmiddels exact gematchte schemahash.

## Mondelinge formulering voor de codewalkthrough

> "Ik heb historische onderzoeksbestanden onveranderd gehouden en een Python-codebase ontwikkeld die de ondersteunde offline-stappen opnieuw uitvoert. Op een afzonderlijke lokale Windows-kloon met schone Python-omgeving zijn 27 tests en de geïntegreerde 778-paren-archiefpipeline geslaagd, inclusief de tests voor de pair-rankingcorrectie. De vier finale macro-F1-waarden zijn identiek; pair-ranking wordt in nieuwe runs met halve tie-credit berekend en oude strict-win-uitkomsten worden afzonderlijk verantwoord. De historische schemahash is exact herleid, maar de originele Ollama-requestopbouw en enkele scripts ontbreken. Daarom claim ik geen exacte historische live-reproductie."

**Zorg dat deze uitleg aansluit op je eigen begrip: probeer zelf in VS Code een of twee functies te verklaren zonder dit document voor te lezen.**
