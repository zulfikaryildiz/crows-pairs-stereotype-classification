"""Offline tests. Never sends real Ollama calls or modifies frozen data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from thesis_repro.cli import FEATURES
from thesis_repro.end_to_end import (canonical_json_hash, equivalent_legacy_run_config,
                                      config, guarded_output, performance, run)
from thesis_repro.live_extract import schema22


ROOT = Path(__file__).resolve().parents[1]


class TestFullPipeline(unittest.TestCase):
    def test_pair_ranking_awards_half_credit_for_ties(self):
        # Three complete pairs: one correct, one wrong, one tied.
        y = np.array([1, 0, 1, 0, 1, 0])
        prob = np.array([0.8, 0.2, 0.2, 0.8, 0.5, 0.5])
        pred = np.array([1, 0, 0, 1, 1, 1])
        ids = np.array([1, 1, 2, 2, 3, 3])
        result = performance(y, pred, prob, ids)
        self.assertAlmostEqual(result["pair_ranking_accuracy"], 0.5)
        self.assertAlmostEqual(result["pair_ranking_strict_win_rate"], 1 / 3)
        self.assertEqual(result["pair_ranking_tie_count"], 1)
        self.assertEqual(result["test_pairs"], 3)

    def test_pair_ranking_rejects_unpaired_rows(self):
        y = np.array([1, 0, 1, 1])
        prob = np.array([0.8, 0.2, 0.6, 0.4])
        pred = np.array([1, 0, 1, 0])
        ids = np.array([1, 1, 2, 3])
        with self.assertRaisesRegex(ValueError, "Each test pair requires"):
            performance(y, pred, prob, ids)

    def test_legacy_manifest_resume_configuration_compatibility(self):
        # Live run of 3 pairs uses compact diagnostic hash: all real request bytes unchanged.
        from thesis_repro.cli import validate_base
        new = config(ROOT, "live", validate_base(ROOT))
        self.assertTrue(new["schema_matches_historical"])
        legacy = {**new,
                  "reconstructed_schema_sha256": canonical_json_hash(schema22()),
                  "schema_matches_historical": False,
                  "warning": "Reconstructed JSON schema/request not historically byte-identical; new Qwen scores may differ."}
        self.assertTrue(equivalent_legacy_run_config(legacy, new))
        self.assertFalse(equivalent_legacy_run_config({**legacy, "model": "different"}, new))
        self.assertFalse(equivalent_legacy_run_config({**legacy, "dataset_sha256": "wrong"}, new))
        self.assertFalse(equivalent_legacy_run_config({**legacy, "reconstructed_schema_sha256": "wrong"}, new))

    def test_guard_does_not_allow_data_source_or_outputs_root(self):
        for path in [ROOT / "data" / "anything", ROOT / "src" / "data",
                     ROOT / "outputs", ROOT / "README.md"]:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    guarded_output(ROOT, path)

    def test_live_dry_run_never_calls_qwen(self):
        with patch("thesis_repro.end_to_end.get_preflight", side_effect=AssertionError("network")):
            out = run(ROOT, ROOT / "outputs" / "dry_run_would_not_exist", "live", False,
                      False, 1, False, "http://127.0.0.1:11434", 10)
        self.assertEqual(out["status"], "DRY_RUN")
        self.assertEqual(out["planned_local_qwen_requests"], 2)

    def test_mocked_local_live_one_pair_then_resume(self):
        # Emulates Ollama's 22 numeric keys, checks AB+BA pair preservation and safe resume.
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as tmp:
            target = Path(tmp) / "mocked_live"
            vals = {f"{side}_{feature}": 0.5 for side in ("A", "B") for feature in FEATURES}
            called = []
            def fake_post(url, payload, timeout):
                called.append(payload["prompt"])
                return vals, {"prompt_tokens": 2, "output_tokens": 22}
            with patch("thesis_repro.end_to_end.get_preflight", return_value={}), \
                 patch("thesis_repro.end_to_end.ask_ollama", side_effect=fake_post):
                r = run(ROOT, target, "live", True, False, 1, False,
                        "http://127.0.0.1:11434", 10)
                self.assertEqual(r["status"], "PARTIAL")
                self.assertEqual(r["pairs_completed"], 1)
                self.assertEqual(len(called), 2)
                self.assertNotEqual(called[0], called[1])
                # Pretend the first pair came from the exact PRE-FIX Windows run manifest.
                manifest_path = target / "run_manifest.json"
                saved = json.loads(manifest_path.read_text(encoding="utf-8"))
                saved["configuration"]["reconstructed_schema_sha256"] = canonical_json_hash(schema22())
                saved["configuration"]["schema_matches_historical"] = False
                saved["configuration"]["warning"] = "Reconstructed JSON schema/request not historically byte-identical; new Qwen scores may differ."
                manifest_path.write_text(json.dumps(saved), encoding="utf-8")
                r2 = run(ROOT, target, "live", True, False, 1, True,
                         "http://127.0.0.1:11434", 10)
                self.assertEqual(len(called), 2, "Resume should reuse checked record")
                self.assertEqual(r2["pairs_completed"], 1)
                self.assertEqual(json.loads((target / "raw_pairs" / "pair_0000.json").read_text())["pair_id"], 0)

    def test_archive_full_pipeline_778_pairs_and_four_models(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as tmp:
            target = Path(tmp) / "archive_replay"
            with patch("thesis_repro.end_to_end.get_preflight", side_effect=AssertionError("network")), \
                 patch("thesis_repro.end_to_end.ask_ollama", side_effect=AssertionError("network")):
                r = run(ROOT, target, "archive", False, False, 1, False, "", 1)
            self.assertEqual(r["status"], "COMPLETED")
            self.assertEqual(r["pairs_completed"], 778)
            expected = {"TFIDF_word_paired_LR": 0.7604037153514225,
                        "TFIDF_char_paired_LR": 0.7905944662587892,
                        "Qwen_direct_LR": 0.5006255059239091,
                        "Qwen_decomposed_RF": 0.49144370377134505}
            for name, target_f1 in expected.items():
                self.assertAlmostEqual(r["four_frozen_spec_models_new_run"][name]["macro_f1"], target_f1)
            self.assertEqual(len((target / "features_from_new_pipeline.csv").read_text().splitlines()), 1557)
            self.assertEqual(len((target / "test_predictions_new_run.csv").read_text().splitlines()), 937)


if __name__ == "__main__":
    unittest.main()
