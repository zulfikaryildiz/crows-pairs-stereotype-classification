# Uitgevoerde controle van de addon (zonder echte Qwen-inferentie)

1. De scriptbron is syntactisch gecompileerd met Python `py_compile`.
2. `--stage check` is tegen de werkelijke, uit het aangeleverde `Sprint6_Data_Evidence.zip` uitgepakte originele dataset en frozen splits uitgevoerd: beiden SHA-256 exact; 778 paren, verdeling 544/117/117 en 20 prompt-development paren exact.
3. Een lokale mock-integratietest (geen netwerk/Ollama/Qwen) heeft alle fases doorlopen: 40 dev, 234 val en 234 test mock-calls, inclusief voortzetting na 3 opgeslagen aanroepen en evaluatie van 117 validatie- en 117 testparen.
4. Geen oorspronkelijke CrowS-Pairs data, Git-repository, Qwen-antwoorden of modelvoorspellingen zijn bij deze controle aangepast.

**Nog niet geverifieerd:** uitvoering tegen de eigen Ollama-installatie van de student; werkelijke beschikbaarheid van de modeldigest, quantisatie, API-compatibiliteit en feitelijke Qwen-antwoordkwaliteit. Daarom moet de student eerst uitsluitend `--stage check` lokaal uitvoeren. Er is nog geen nieuwe wetenschappelijke uitkomst uit experiment C.
