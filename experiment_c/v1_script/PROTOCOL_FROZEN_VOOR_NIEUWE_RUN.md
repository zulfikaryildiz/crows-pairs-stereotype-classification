# Aanvullend experiment C — protocolv1

Datum van dit voorgestelde protocol: 1 november 2026. De originele historische testset is **reeds geëvalueerd** in het eerdere onderzoek; dit protocol kan die test **niet** prospectief onafhankelijk maken.

**Onderzoeksvraag:** onderscheiden directe, op een vaste A/B-keuze gebaseerde Qwen3:4b-antwoorden de benchmark-zinparen beter dan de historische, grotendeels gelijke scorevectors? Dit is een *descriptieve vergelijking van twee verschillende taken/prompts* en geen geïsoleerd causaal effect van één verandering.

**Exploratieve analyse:** vaste prompt zonder gold-labels; 20 train-only development paren eerst, 117 validatie, 117 bestaande test. AB en BA ieder eenmaal; geen ties toegestaan in outputschema, maar ongeldige reacties tellen als missing en moeten gemeld worden. Hoofdmaat: per paar gemiddelde correctheid over AB/BA (0, .5, 1). Secundair: keuzeconsistentie bij positiewisseling, A-choice ratio, AB/BA accuracies, gender vs race-color, stereo vs antistereo. Onzekerheid: 10.000 pair-bootstrap draws en 10.000 paired-label signflips, seed 42, uitsluitend exploratief. Er is geen hertraining van de oorspronkelijke vier classifiers.

**Vervuilingsbeperkingen:** Alle labels zijn als openbare benchmarklabels eerder door onderzoekers geanalyseerd. Ook de nieuwe validatiesplit is daarom niet onaangetast door eerder onderzoekerswerk. Geen claims over generalisatie buiten CrowS-Pairs. Geen nieuwe testselectie. Alle afwijkingen of API-schemafouten worden gerapporteerd; niet stilzwijgend gefilterd.

**Beslisregel:** we beschrijven de waargenomen resultaten ook als de directe forced-choice-scores tegenvallen; we promoten geen versie via de finale testsplit. Een positief resultaat kan een representatie/promptverschil suggereren, maar kan niet bewijzen welke ontwerpfactor de afwijking veroorzaakt.

De machineleesbare volledige lock (inclusief exacte prompt) wordt automatisch eenmalig geschreven als `protocol_locked.json` zodra de eerste live fase start. Het uitvoerscript controleert bij elke vervolgrun de hash van die lock. Gebruik het oorspronkelijke codearchief uitsluitend **read-only**.
