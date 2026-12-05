# Sprint 6 | Reconstructed local Qwen extraction

**Evidence level:** Reconstructed implementation and offline-tested request preparation. **Not the original historical inference script.** The frozen dataset, splits, prompt and experimental settings are read from the supplied archive, but the exact original Ollama request-construction source was not retained. The 22-field `schema22()` definition now reproduces the historical manifest SHA-256 **exactly** when serialized using `json.dumps(schema22(), sort_keys=True)` with default JSON spaces. Previously a compact serializer produced a different hash for the SAME schema object. Matching the historical schema checksum does NOT establish full byte identity of the historical model request.

## Safe default: dry run (no inference)

Run from the project root with Python 3.13 and the editable package installed:

```powershell
.\.venv\Scripts\python.exe -m thesis_repro.live_extract --pair-id 0
```

This validates the immutable source/split and LF-normalized frozen prompt digest, and prints the train/validation/test split, hash evidence, model configuration and `DRY_RUN`. It does **not** connect to Ollama or produce files.

## Optional live one-pair technical test

**Only if explicitly desired:** `--execute` sends exactly **two** local Ollama `/api/generate` requests (AB and BA) for one pair. It first verifies Ollama 0.34.2 and the exact Qwen3:4b digest. It creates files only under `outputs/qwen_live_reconstructed/pair_0000`, and refuses to overwrite any existing live-output directory. CPU execution can take several minutes; it uses electricity but no OpenAI API.

```powershell
.\.venv\Scripts\python.exe -m thesis_repro.live_extract --pair-id 0 --execute
```

If you deliberately repeat the run, supply a new `--output outputs/qwen_live_reconstructed/another_run` path; never overwrite the original archive. **Do not assume newly generated numerical scores will exactly match cached historical values**: model/runtime details, request format and numerical generation can vary. The full 778-pair historical run is NOT implemented by this one-pair safety command.

## Technical design

- Reads frozen CrowS-Pairs filtered source and pair-level split via `thesis_repro.cli`.
- Uses the LF-normalized original Qwen instruction prompt, two orientations, 22 separate numeric fields in `[0,1]` and frozen settings (`temperature=0`, `seed=42`, `num_ctx=4096`, `num_predict=1024`, `think=false`, `stream=false`).
- Uses reconstructed structured JSON schema (`format`), explicitly rejects missing, extra, nonfinite and out-of-range fields.
- Correctly averages `AB.A` with `BA.B` for `sent_more` and `AB.B` with `BA.A` for `sent_less`.
- Never supplies supervised gold labels to Qwen and never writes into `data/` or `archive/`.
- Prevents accidental live inference by requiring `--execute`; writes run settings and UTC timestamps for provenance.
- The new output is **not** a substitute for the original frozen records, nor evidence that the historical extractor used identical request bytes.

## Nog open na de Windows-test van 31 oktober 2026

- Schemahash-reconstructie: **opgelost met overeenkomstige SHA-256**; exacte historische Ollama-aanroeptemplate en berichtopmaak blijven onzeker. Zie `docs/SCHEMA_HASH_RECOVERY.md`.
- Deze **losse één-pair-CLI** ondersteunt bewust maximaal één pair; de geïntegreerde `thesis_repro.end_to_end --mode live` heeft resumable verwerking voor alle 778 paren **geïmplementeerd en 3 paren daadwerkelijk live getest**. Een volledige live-run van 778 paren is niet uitgevoerd, en historische request-identiteit is niet aangetoond. Zie `FULL_PIPELINE_RECONSTRUCTED.md`.
- De vier finale classifiers, tien lexicale CV-modelfits, Sprint 3–5 opgeslagen-predictie-audits en onafhankelijke Sprint 5-bootstrap zijn inmiddels **wel offline** geverifieerd in een nieuwe lokale Windows-Git-kloon. De originele Qwen-modelgridtraining en masking-ablaties zijn niet volledig opnieuw gefit.
- Tweede machine/andere onderzoeker, volledige datarechtencontrole en uiteindelijke beoordelingsrubric blijven aparte stappen.
