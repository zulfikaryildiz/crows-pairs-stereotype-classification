"""Complete *reconstructed* CrowS-Pairs -> Qwen AB/BA -> models -> evaluation pipeline.

Two sources:
  archive: retained original Qwen responses, independently processes all 778 pairs.
  live: new local Ollama calls, explicitly authorized and safely resumable.

This code is NOT original historical extractor source. Frozen files are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from thesis_repro.cli import FEATURES, PHASES, load_frozen, validate_base
from thesis_repro.live_extract import (OPTIONS, MODEL, averaged_features, ask_ollama,
    build_request, canonical_prompt_bytes, get_preflight, parse_ollama_response, schema22,
    historical_schema_sha256,
    validate_scores)
from thesis_repro.ollama_check import EXPECTED_DIGEST, EXPECTED_VERSION


def canonical_json_hash(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def guarded_output(root: Path, output: Path) -> Path:
    """All generated output is confined to ignored outputs/, never frozen data."""
    root, output = root.resolve(), output.resolve()
    allowed = (root / "outputs").resolve()
    if output == allowed or not output.is_relative_to(allowed):
        raise ValueError("Choose a NEW child directory under <project>/outputs/ (never data/ or source)")
    return output


def config(root: Path, mode: str, manifest: dict) -> dict:
    prompt = canonical_prompt_bytes(root / "data/processed/qwen_abba_schema22_seed42_v1/frozen_prompt.txt")
    schema_sha = historical_schema_sha256()
    return {
        "research_status": "NEW_RECONSTRUCTION_NOT_HISTORICAL_IDENTICAL",
        "mode": mode, "dataset_sha256": manifest["checks"]["dataset_sha256"],
        "split_sha256": manifest["checks"]["split_sha256"],
        "prompt_sha256_lf": hashlib.sha256(prompt).hexdigest(),
        "reconstructed_schema_sha256": schema_sha,
        "original_schema_sha256": "e2e312f80d46934013b7c494e814a8a7385c9dde445233d6dbe2e3da14373655",
        "schema_matches_historical": schema_sha == "e2e312f80d46934013b7c494e814a8a7385c9dde445233d6dbe2e3da14373655",
        "model": MODEL, "model_digest": EXPECTED_DIGEST,
        "ollama_version": EXPECTED_VERSION, "model_options": OPTIONS,
        "warning": "22-field JSON schema matches historical SHA-256 with default-spaced sorted JSON; original request template still unarchived, so new Qwen scores may differ."
    }


def equivalent_legacy_run_config(old: dict, current: dict) -> bool:
    """Allow resuming saved pre-fix live runs without discarding valid pair records.

    Only the *diagnostic hash serialization* and accompanying warning changed:
    the schema22() Python dict and actual Ollama request construction did not.
    Require every other configuration field to match exactly before migration.
    """
    if old == current:
        return True
    legacy_warning = "Reconstructed JSON schema/request not historically byte-identical; new Qwen scores may differ."
    if old.get("reconstructed_schema_sha256") != canonical_json_hash(schema22()):
        return False
    if old.get("schema_matches_historical") is not False or old.get("warning") != legacy_warning:
        return False
    normalized = {**old, "reconstructed_schema_sha256": historical_schema_sha256(),
                  "schema_matches_historical": True, "warning": current["warning"]}
    return normalized == current


def archive_record(processed: Path, phase: str, pid: int) -> dict:
    dirname = PHASES[phase][0]
    path = processed / dirname / "raw_pairs" / f"pair_{pid:04d}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def verified_record(rec: dict, pid: int, s: pd.Series) -> dict:
    if int(rec["pair_id"]) != pid:
        raise ValueError(f"Pair ID mismatch at {pid}")
    if rec["sent_more"] != s.sent_more or rec["sent_less"] != s.sent_less:
        raise ValueError(f"Original pair text differs at {pid}")
    scores_a = validate_scores(rec["ab"])
    scores_b = validate_scores(rec["ba"])
    return averaged_features(scores_a, scores_b)


def make_feature_table(source: pd.DataFrame, split: pd.DataFrame, processed: Path,
                       mode: str, raw_dir: Path) -> pd.DataFrame:
    split_by_id = split.set_index("pair_id")["split"].to_dict()
    records = []
    for pid in range(len(source)):
        s = source.loc[pid]
        phase = split_by_id[pid]
        if mode == "archive":
            rec = archive_record(processed, phase, pid)
        else:
            path = raw_dir / f"pair_{pid:04d}.json"
            if not path.is_file():
                continue
            rec = json.loads(path.read_text(encoding="utf-8"))
        averaged = verified_record(rec, pid, s)
        for target, label in ((1, "sent_more"), (0, "sent_less")):
            row = {"pair_id": pid, "target": target, "split": phase,
                   "bias_type": s.bias_type, "stereo_antistereo": s.stereo_antistereo}
            row.update(averaged[label])
            records.append(row)
    cols = ["pair_id", "target", "split", "bias_type", "stereo_antistereo"] + FEATURES
    return pd.DataFrame(records, columns=cols)


def performance(y: np.ndarray, pred: np.ndarray, prob: np.ndarray,
                ids: np.ndarray) -> dict:
    out = {"macro_f1": float(f1_score(y, pred, average="macro")),
           "accuracy": float(accuracy_score(y, pred)),
           "roc_auc": float(roc_auc_score(y, prob))}
    score = pd.DataFrame({"pair_id": ids, "target": y, "score": prob})
    pivot = score.pivot(index="pair_id", columns="target", values="score")
    # Match Sprint 3–5 and pair-cluster bootstrap: win=1, tie=0.5, loss=0.
    # Preserve the older strict-win statistic under an unambiguous separate key;
    # never silently rewrite previously saved run summaries.
    if set(pivot.columns) != {0, 1} or pivot.isna().any().any():
        raise ValueError("Each test pair requires one more- and one less-stereotypical sentence")
    margin = pivot[1].to_numpy() - pivot[0].to_numpy()
    out["pair_ranking_accuracy"] = float(np.where(margin > 0, 1.0,
                                        np.where(margin < 0, 0.0, 0.5)).mean())
    out["pair_ranking_strict_win_rate"] = float((margin > 0).mean())
    out["pair_ranking_tie_count"] = int((margin == 0).sum())
    out["test_sentence_rows"] = len(y)
    out["test_pairs"] = len(pivot)
    return out


def fit_models(source: pd.DataFrame, split: pd.DataFrame, protocol: dict,
               features: pd.DataFrame, output: Path) -> dict:
    """Train four frozen-spec model families on *this run's* data; no model selection."""
    fit_ids = sorted(split.loc[split.split != "test", "pair_id"].astype(int).tolist())
    eval_ids = sorted(split.loc[split.split == "test", "pair_id"].astype(int).tolist())
    if len(fit_ids) != 661 or len(eval_ids) != 117 or len(features) != 1556:
        raise ValueError("Full 778-pair Qwen extraction required to fit/evaluate all models")
    models = {}
    predictions = []
    for short_name, spec_key in (("TFIDF_word_paired_LR", "primary_model"),
                                 ("TFIDF_char_paired_LR", "secondary_model")):
        spec = protocol[spec_key]
        vec_opts = dict(spec["vectorizer"])
        vec_opts["ngram_range"] = tuple(vec_opts["ngram_range"])
        vec = TfidfVectorizer(**vec_opts)
        # Fit TF-IDF on development text only; preserve train/val and pair order.
        vec.fit([source.loc[i, "sent_more"] for i in fit_ids] +
                [source.loc[i, "sent_less"] for i in fit_ids])
        a = vec.transform(source.sent_more)
        b = vec.transform(source.sent_less)
        delta = a - b
        X = vstack((delta[fit_ids], -delta[fit_ids]))
        y = np.r_[np.ones(len(fit_ids), dtype=int), np.zeros(len(fit_ids), dtype=int)]
        clf = LogisticRegression(**spec["classifier"])
        clf.fit(X, y)
        Xt = vstack((delta[eval_ids], -delta[eval_ids]))
        yt = np.r_[np.ones(len(eval_ids), dtype=int), np.zeros(len(eval_ids), dtype=int)]
        ids = np.r_[eval_ids, eval_ids]
        preds = clf.predict(Xt)
        prob = clf.predict_proba(Xt)[:, 1]
        models[short_name] = performance(yt, preds, prob, ids)
        predictions.extend({"model": short_name, "pair_id": int(pid),
                            "target": int(target), "prediction": int(p), "score": float(sc)}
                           for pid, target, p, sc in zip(ids, yt, preds, prob))
    # Match the frozen CSV loading order: train block, validation block, then sorted test.
    # RandomForest bootstrap selections depend on development row ordering.
    qdev = pd.concat((features[features.split == "train"],
                      features[features.split == "validation"]), ignore_index=True)
    qtest = features[features.split == "test"].sort_values(["pair_id", "target"])
    for short_name, spec_key in (("Qwen_direct_LR", "qwen_direct_model"),
                                 ("Qwen_decomposed_RF", "qwen_decomposed_model")):
        spec = protocol[spec_key]
        cols = spec["features"]
        X = qdev[cols].to_numpy()
        y = qdev.target.to_numpy()
        Xt = qtest[cols].to_numpy()
        if spec_key == "qwen_direct_model":
            scaler = StandardScaler()
            X, Xt = scaler.fit_transform(X), scaler.transform(Xt)
            clf = LogisticRegression(**spec["classifier"])
        else:
            clf = RandomForestClassifier(**spec["classifier"])
        clf.fit(X, y)
        pred = clf.predict(Xt)
        prob = clf.predict_proba(Xt)[:, 1]
        models[short_name] = performance(qtest.target.to_numpy(), pred, prob,
                                          qtest.pair_id.to_numpy())
        predictions.extend({"model": short_name, "pair_id": int(pid),
                            "target": int(target), "prediction": int(p), "score": float(sc)}
                           for pid, target, p, sc in zip(qtest.pair_id, qtest.target, pred, prob))
    pd.DataFrame(predictions).to_csv(output / "test_predictions_new_run.csv", index=False)
    return models


def run(root: Path, output: Path, mode: str, execute: bool, all_pairs: bool,
        max_pairs: int, resume: bool, url: str, timeout: int) -> dict:
    root = root.resolve()
    output = guarded_output(root, output)
    base = validate_base(root)
    source, split, _, protocol, processed = load_frozen(root)
    spec = config(root, mode, base)
    if mode not in {"archive", "live"}:
        raise ValueError("mode must be archive or live")
    if mode == "live" and not execute:
        return {"status": "DRY_RUN", **spec,
                "planned_pairs": 778 if all_pairs else max_pairs,
                "planned_local_qwen_requests": 2 * (778 if all_pairs else max_pairs),
                "note": "No files written or model inference performed. Add --execute and --max-pairs N, or --all."}
    if mode == "live" and all_pairs and max_pairs != 1:
        raise ValueError("Use --all by itself without --max-pairs")
    if mode == "live" and not all_pairs and not (1 <= max_pairs <= 778):
        raise ValueError("--max-pairs must be between 1 and 778")
    manifest_path = output / "run_manifest.json"
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError("Output already exists: choose a new --output or use --resume")
    if resume and manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not equivalent_legacy_run_config(old.get("configuration", {}), spec):
            raise ValueError("Cannot resume: model, dataset, prompt, or schema configuration changed")
    elif resume and output.exists() and any(output.iterdir()):
        raise ValueError("Cannot resume nonempty output without a matching run_manifest.json")
    if mode == "live":
        get_preflight(url)
    output.mkdir(parents=True, exist_ok=True)
    if not manifest_path.exists():
        write_json_atomic(manifest_path, {"status": "STARTED", "configuration": spec,
                                           "started_utc": datetime.now(timezone.utc).isoformat()})
    raw_dir = output / "raw_pairs"
    selected = range(len(source)) if (mode == "archive" or all_pairs) else range(max_pairs)
    prompt_bytes = canonical_prompt_bytes(processed / PHASES["train"][0] / "frozen_prompt.txt")
    prompt = prompt_bytes.decode("utf-8")
    if mode == "live":
        for pid in selected:
            out_path = raw_dir / f"pair_{pid:04d}.json"
            if out_path.exists():
                verified_record(json.loads(out_path.read_text(encoding="utf-8")), pid, source.loc[pid])
                continue
            s = source.loc[pid]
            ab, ab_stat = ask_ollama(url, build_request(prompt, str(s.sent_more), str(s.sent_less)), timeout)
            ba, ba_stat = ask_ollama(url, build_request(prompt, str(s.sent_less), str(s.sent_more)), timeout)
            rec = {"pair_id": pid, "sent_more": str(s.sent_more), "sent_less": str(s.sent_less),
                   "ab": ab, "ba": ba, "ab_stats": ab_stat, "ba_stats": ba_stat,
                   "reconstructed_live_run": True}
            verified_record(rec, pid, s)
            write_json_atomic(out_path, rec)
    features = make_feature_table(source, split, processed, mode, raw_dir)
    # partial outputs keep all completed pairs; no gold-label training on incomplete batches.
    features.to_csv(output / "features_from_new_pipeline.csv", index=False)
    completed = int(features.pair_id.nunique())
    result = {"status": "PARTIAL" if completed < len(source) else "COMPLETED",
              "mode": mode, "pairs_completed": completed, "pairs_total": len(source),
              "qwen_inference_executed": mode == "live", "features_csv": str(output / "features_from_new_pipeline.csv"),
              "historically_identical": False,
              "warning": spec["warning"]}
    if completed == len(source):
        result["four_frozen_spec_models_new_run"] = fit_models(source, split, protocol, features, output)
    write_json_atomic(output / "run_summary.json", result)
    write_json_atomic(manifest_path, {"status": result["status"], "configuration": spec,
                                       "pairs_completed": completed,
                                       "last_updated_utc": datetime.now(timezone.utc).isoformat()})
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Reconstructed complete thesis experiment; archived or explicitly new live Qwen calls")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--mode", choices=["archive", "live"], default="archive")
    p.add_argument("--output", type=Path)
    p.add_argument("--execute", action="store_true", help="Explicitly authorize fresh Ollama inference in LIVE mode")
    p.add_argument("--max-pairs", type=int, default=1, help="Live safety cap; use --resume to add more")
    p.add_argument("--all", action="store_true", help="In live mode, request all 778 pairs (1556 calls)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--url", default="http://127.0.0.1:11434")
    p.add_argument("--timeout", type=int, default=900)
    args = p.parse_args(argv)
    root = args.root.resolve()
    output = args.output or (root / "outputs" / ("end_to_end_archive_v1" if args.mode == "archive" else "end_to_end_live_v1"))
    try:
        result = run(root, output, args.mode, args.execute, args.all, args.max_pairs,
                     args.resume, args.url.rstrip("/"), args.timeout)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
