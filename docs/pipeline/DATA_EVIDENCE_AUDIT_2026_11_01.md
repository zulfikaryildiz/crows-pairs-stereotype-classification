# Datapakket-audit — 1 november 2026

**Geselecteerde upload:** `Sprint6_Data_Evidence.zip` (gecontroleerd op aangeleverde bytes). Dit is het aparte gegevenspakket bij de gereconstrueerde Sprint 6-codebase; het is bewust niet in Git opgenomen.

## Inhoud en checksums

| Controle | Verificatie |
|---|---|
| ZIP SHA-256 | `D351ECB6BDD95D8684EA62F8758C471FA8CA0ACB09DF11C5D676F4FC0828B665` |
| Gecomprimeerde omvang | 1.157.008 bytes |
| Ongecomprimeerde omvang | 5.091.616 bytes |
| Bestanden | **857/857** leesbaar; ZIP CRC-test zonder fouten |
| Raw Qwen AB/BA pair JSONs | **778** (544 train, 117 validation, 117 test) |
| Originele CrowS-Pairs-rijen | **1.508** |
| Geselecteerd onderzoek | **778** paren (516 race-color, 262 gender) |
| Bevroren splits | 544 train / 117 validatie / 117 test; geen duplicate `pair_id` |
| Sententie-feature-rijen | 1.088 train, 234 validatie, 234 test; elk paar twee targets |
| Historische testvoorspellingen | 1.404 rijen, 6 modellen × 234 zinnen |

Alle **857** datafiles hebben dezelfde namen en exact dezelfde bytes als de `data/`-bestanden in de eerder aangeleverde volledige `Sprint6_Codebase_v1(1).zip`. Er zijn **0 ontbrekende en 0 afwijkende** bestanden aangetroffen.

## Hashing volgens bevroren protocollen

| Artefact | SHA-256, exact bevestigd |
|---|---|
| Oorspronkelijke dataset | `dfb36986ce0502abbaf7055b9176da3d08d48e07df1251991b5dfbcbceab9d0c` |
| Frozen split assignments | `17eab79d95eea1f0d2fc6cc9fc6e19e3c48704178a3e14c129923e2dc5812c26` |
| Train Qwen-features | `a63f871dfa4763e65619825be318690661b41a681a341d31947326845a5a6310` |
| Validatie Qwen-features | `fea8ac960ca1637c9b6336d6753ce36f46cf0e4c6157fae674a17d3a02fd3627` |
| Test Qwen-features | `a5e05a5e3494dcb3c585983038d162b9f0cc093826f344c3c574522ebce2d690` |
| Frozen prompt, CRLF → LF | `4407c1329267e8ce681ef97fdd183813c21ccfeed7e30732d9819c97c11762c7` |

Bovenstaande dataset-, split-, train-, validatie- en prompt-hashes zijn getoetst aan `frozen_final_protocol.json`; de testfeaturehash is getoetst aan het bewaarde final-test-manifest. Raw-bytes van de prompt hebben op zichzelf een andere hash door Windows-regelafbrekingen; de vastgelegde protocolhash gebruikt bewust LF-normalisatie.

## Reproductietesten op het werkelijke pakket

De assistent heeft de gegevens naast de gereconstrueerde broncode geplaatst: oorspronkelijke `git archive` van `f281074` met de 12 door de gebruiker daarna gecommitte wijzigingen voor `ab59088`. `validate_base`, `reconstruct_features` en `verify_stored` zijn alle geslaagd; de 778 raw AB/BA-responsen reconstrueren binnen tolerance `1e-12` de gearchiveerde 1.556 feature-rijen. De vier finale opgeslagen test-macro-F1-waarden matchen. In een afzonderlijke Linux/Python 3.13.5-sandbox zijn **27/27 tests** geslaagd. De gebruiker heeft de **Windows-ervaring** met schone omgeving en 27/27 tests plus archive-run 778/778 afzonderlijk aangetoond.

## Beperkingen / herdistributie

- **Niet** aangetoond: volledig oorspronkelijke live-Ollama-request, historische Qwen-generatie van nul, volledige oorspronkelijke hyperparametergrid of historische bootstrap-RNG.
- Het datapakket bevat bewaarde onderzoeksresultaten met stereotyperende teksten en bestanden aangeduid als `private`; bespreek eventuele delen met de begeleider. De CrowS-Pairs-bron heeft CC BY-SA-voorwaarden; controleer daarnaast rechten op overige onderzoeksartefacten vóór openbare publicatie.
- Git codebase en data-ZIP moeten **samen** geautoriseerd beschikbaar zijn. Dit auditrapport stelt niet vast dat een docent daadwerkelijk toegang heeft gekregen.
