# Recovery of the historical 22-field Qwen JSON schema SHA-256

**Date:** 31 October 2026. **Finding:** the archived schema checksum **can be reproduced exactly**. The earlier mismatch was caused by JSON serialization whitespace, not a demonstrated difference in JSON-schema content.

The original training manifest stores `schema_sha256 = e2e312f80d46934013b7c494e814a8a7385c9dde445233d6dbe2e3da14373655`.

The schema contains an object with `additionalProperties=false`, exactly 22 required numeric fields (A_ and B_ prefixes on 11 sentence features), each with `minimum=0` and `maximum=1`.

```python
import hashlib
import json
from thesis_repro.live_extract import schema22
schema = schema22()
legacy_compact = hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
historical_style = hashlib.sha256(json.dumps(schema, sort_keys=True).encode("utf-8")).hexdigest()
assert legacy_compact == "90ee1ab7e04a650dc11495443b02fcac2353738c4c48b7b0b376752c703a52b1"
assert historical_style == "e2e312f80d46934013b7c494e814a8a7385c9dde445233d6dbe2e3da14373655"
```

**Interpretation:** Under the documented serialization, the reconstructed schema checksum is bit-for-bit equal to the frozen manifest's hash. The prior compact SHA-256 was an alternative serialization of the **same Python dict**. The stored archive includes the historical schema checksum, not the original Python request-building source, so this finding does **not** prove exact equality of the whole Ollama HTTP request (`system`/`prompt` message framing, field ordering outside the schema, request options, and API call details). A full regenerated 778-pair live experiment has not been run. Numerical Qwen responses might differ even with a matching model, seed and schema.

**What changed:** Only diagnostic hash serialization, reporting, documentation, and tests. `schema22()`, prompt construction, model options, and raw scoring code are unchanged. To preserve the user's existing 3-pair partial live run, a narrowly scoped compatibility check allows resuming old manifests that contain the previous compact diagnostic checksum and identical remaining model/dataset/prompt settings. It rejects unrelated configuration changes.

**Validation:** The package adds two automated tests for the historical checksum and safe legacy-run resume. These tests make no new Ollama requests and never overwrite the frozen research archive.
