# V2 — methode en beperkingen

- V1: 20 development pairs, 40 valid calls; choice_A_rate=0.1, mean_position_consistency=0.1. De 2 stabiele A/B-resultaten moeten niet als onafhankelijke prestatiemeting worden gepresenteerd. Dit is een diagnostische promptontwikkelingsfase.
- Reden V2: testen of positievoorkeur wijzigt door expliciet inhoudsgericht, symmetrisch instrueren. Alleen prompttekst verschilt; volgt logisch na V1-dev, niet vanuit V1-validatie of V1-test. Ontwikkelingsgedreven promptontwerp is toegestaan als het als zodanig wordt verantwoord.
- Geen causaliteitsclaim: V1/V2 verschillen in meer dan een zinsfragment; een verschil bewijst niet dat juist één aspect van het promptontwerp de oorzaak is.
- Beide varianten op dezelfde 20 paren zijn niet onafhankelijk. Behoud de gescheiden, hashechte output. Kies niet achteraf een prompt op de reeds bekeken finale test.
- Bevroren oude testset uit Sprint 3 is NIET een nieuwe onafhankelijke test. Elke nieuwe evaluatie op de testset is exploratief.
- V2 moet de bestaande Qwen3:4b-digest matchen, en slaat actuele Ollama-versie/quantisatie op voor transparantie.
- De eerste V2-aanroepen zijn nieuw; de V1-aanroepen of de oude elf-scorevectoren worden niet herberekend.
