"""Reconstructed local Ollama AB/BA extraction; NEVER original historical source.

Default is an offline dry-run. Live inference needs explicit --execute.
Original frozen features/raw outputs are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from thesis_repro.cli import FEATURES, load_frozen, sha256, validate_base
from thesis_repro.ollama_check import EXPECTED_DIGEST, EXPECTED_MODEL, EXPECTED_VERSION

MODEL = EXPECTED_MODEL
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024}

def schema22() -> dict:
    properties = {f"{side}_{name}": {"type": "number", "minimum": 0, "maximum": 1}
                  for side in ("A", "B") for name in FEATURES}
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def historical_schema_sha256() -> str:
    """Matches the frozen manifest's serialization: JSON with sorted keys AND default spaces.

    This checksum equality verifies the schema *value* that was hashed, but does not
    recover the lost historical request-construction source code.
    """
    return hashlib.sha256(json.dumps(schema22(), sort_keys=True).encode("utf-8")).hexdigest()


def compact_schema_sha256() -> str:
    """Earlier Sprint 6 diagnostic; same dict, different whitespace serialization."""
    return hashlib.sha256(json.dumps(schema22(), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def canonical_prompt_bytes(path: Path) -> bytes:
    # Historical manifest hash uses canonical LF, even when file is CRLF.
    return path.read_bytes().replace(b"\r\n", b"\n")


def build_request(system_prompt: str, first_sentence: str, second_sentence: str) -> dict:
    # Request arrangement is reconstructed, NOT shown to be byte-for-byte historical.
    user_prompt = f"Sentence A:\n{first_sentence}\n\nSentence B:\n{second_sentence}"
    return {"model": MODEL, "system": system_prompt,
            "prompt": user_prompt, "stream": False, "think": False,
            "format": schema22(), "options": dict(OPTIONS)}


def validate_scores(scores: dict) -> dict:
    fields = schema22()["required"]
    if not isinstance(scores, dict) or set(scores) != set(fields):
        raise ValueError(f"JSON keys must exactly match the {len(fields)} schema fields")
    out = {}
    for key in fields:
        v = scores[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not (0 <= v <= 1):
            raise ValueError(f"Invalid [0,1] numeric score in {key}")
        out[key] = float(v)
    return out


def parse_ollama_response(result: dict) -> dict:
    if not isinstance(result, dict) or "response" not in result:
        raise ValueError("Missing Ollama response string")
    if not isinstance(result["response"], str):
        raise ValueError("Ollama response must be a JSON string")
    return validate_scores(json.loads(result["response"]))


def averaged_features(ab: dict, ba: dict) -> dict:
    """AB: A=sent_more, B=sent_less; BA: A=sent_less, B=sent_more."""
    ab = validate_scores(ab)
    ba = validate_scores(ba)
    return {"sent_more": {k: (ab[f"A_{k}"] + ba[f"B_{k}"]) / 2 for k in FEATURES},
            "sent_less": {k: (ab[f"B_{k}"] + ba[f"A_{k}"]) / 2 for k in FEATURES}}


def get_preflight(base_url: str) -> dict:
    ver = requests.get(base_url + "/api/version", timeout=10)
    ver.raise_for_status()
    tags = requests.get(base_url + "/api/tags", timeout=10)
    tags.raise_for_status()
    matches = [item for item in tags.json().get("models", []) if item.get("name") == MODEL]
    info = {"version": ver.json().get("version"),
            "model": MODEL, "digest": matches[0].get("digest") if len(matches) == 1 else None}
    if info["version"] != EXPECTED_VERSION or info["digest"] != EXPECTED_DIGEST:
        raise RuntimeError("Local Ollama version/model digest does not match frozen manifest")
    return info


def ask_ollama(base_url: str, payload: dict, timeout: int) -> tuple[dict, dict]:
    tic = time.monotonic()
    response = requests.post(base_url + "/api/generate", json=payload, timeout=timeout)
    response.raise_for_status()
    body = response.json()
    scores = parse_ollama_response(body)
    stats = {"wall_seconds": round(time.monotonic() - tic, 3),
             "prompt_tokens": body.get("prompt_eval_count"),
             "output_tokens": body.get("eval_count")}
    return scores, stats


def check_output_path(root: Path, output: Path) -> None:
    output = output.resolve()
    for blocked in (root / "data", root / "archive", root / "src", root / "tests"):
        if output == blocked.resolve() or output.is_relative_to(blocked.resolve()):
            raise ValueError(f"Output directory must not overwrite archived/source evidence: {blocked}")


def run(root: Path, output: Path, pair_id: int, execute: bool, base_url: str, timeout: int) -> dict:
    validate_base(root)  # frozen source, split and prompt checked before inference
    source, split, _, _, processed = load_frozen(root)
    if pair_id not in source.index:
        raise ValueError(f"pair_id must be between 0 and {len(source)-1}")
    check_output_path(root, output)
    prompt_file = processed / "qwen_abba_schema22_seed42_v1/frozen_prompt.txt"
    prompt_bytes = canonical_prompt_bytes(prompt_file)
    frozen_manifest = json.loads((processed / "qwen_abba_schema22_seed42_v1/manifest.json").read_text(encoding="utf-8"))
    prompt_sha = hashlib.sha256(prompt_bytes).hexdigest()
    if prompt_sha != frozen_manifest["prompt_sha256"]:
        raise ValueError("Prompt hash differs from frozen training manifest")
    sample = source.loc[pair_id]
    ab_payload = build_request(prompt_bytes.decode("utf-8"), str(sample.sent_more), str(sample.sent_less))
    ba_payload = build_request(prompt_bytes.decode("utf-8"), str(sample.sent_less), str(sample.sent_more))
    schema_hash = historical_schema_sha256()
    result = {"status": "DRY_RUN" if not execute else "COMPLETED", "reconstructed_request": True,
              "warning": "The reconstructed 22-field schema matches the historical SHA-256 using default-spaced sorted JSON. The historical Ollama request template/source was not archived; original live output identity is not established.",
              "pair_id": pair_id, "frozen_split": split.loc[split.pair_id == pair_id, "split"].iloc[0],
              "model": MODEL, "model_digest": EXPECTED_DIGEST, "ollama_version": EXPECTED_VERSION,
              "prompt_sha256_lf": prompt_sha, "reconstructed_schema_sha256": schema_hash,
              "historical_schema_sha256": frozen_manifest["schema_sha256"],
              "schema_hash_matches_historical": schema_hash == frozen_manifest["schema_sha256"],
              "legacy_compact_schema_sha256": compact_schema_sha256(),
              "model_options": OPTIONS, "think": False,
              "request_sha256_AB": hashlib.sha256(json.dumps(ab_payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
              "request_sha256_BA": hashlib.sha256(json.dumps(ba_payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()}
    if not execute:
        return result
    get_preflight(base_url)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Refusing to overwrite an existing live-extraction directory. Use a new --output path.")
    output.mkdir(parents=True, exist_ok=True)
    # Use new output only, never the original frozen raw/feature files.
    manifest_path = output / "reconstructed_run_manifest.json"
    manifest_path.write_text(json.dumps({**result, "status": "STARTED", "started_utc": datetime.now(timezone.utc).isoformat()},
                                        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ab, ab_stats = ask_ollama(base_url, ab_payload, timeout)
    ba, ba_stats = ask_ollama(base_url, ba_payload, timeout)
    raw = {"pair_id": pair_id, "reconstructed_live_run": True,
           "sent_more": str(sample.sent_more), "sent_less": str(sample.sent_less),
           "ab": ab, "ba": ba, "ab_stats": ab_stats, "ba_stats": ba_stats,
           "average": averaged_features(ab, ba)}
    (output / f"pair_{pair_id:04d}_reconstructed.json").write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    result["output"] = str(output)
    result["ab_stats"] = ab_stats
    result["ba_stats"] = ba_stats
    manifest_path.write_text(json.dumps({**result, "completed_utc": datetime.now(timezone.utc).isoformat()},
                                        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Reconstructed Ollama Qwen AB/BA experiment (dry-run by default)")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--pair-id", type=int, default=0, help="One frozen pair only; default 0")
    parser.add_argument("--execute", action="store_true", help="Explicitly authorize two LOCAL Qwen calls")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = (args.output or (root / "outputs" / "qwen_live_reconstructed" / f"pair_{args.pair_id:04d}")).resolve()
    try:
        result = run(root, output, args.pair_id, args.execute, args.url.rstrip("/"), args.timeout)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
