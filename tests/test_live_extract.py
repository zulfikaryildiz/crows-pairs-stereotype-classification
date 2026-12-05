"""Pure offline checks; no Ollama request is issued."""
import json
import tempfile
import unittest
from pathlib import Path

from thesis_repro.cli import FEATURES
from thesis_repro.live_extract import (averaged_features, build_request, check_output_path,
                                       historical_schema_sha256, compact_schema_sha256,
                                       main, schema22, validate_scores)

class TestLiveExtractorOffline(unittest.TestCase):
    def test_exact_schema_field_count(self):
        schema = schema22()
        self.assertEqual(len(schema["required"]), 22)
        self.assertEqual(set(schema["required"]), set(schema["properties"]))
        self.assertFalse(schema["additionalProperties"])

    def test_schema_hash_matches_frozen_original_when_serialized_with_default_spaces(self):
        manifest = json.loads((Path(__file__).resolve().parents[1] /
            "data/processed/qwen_abba_schema22_seed42_v1/manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(historical_schema_sha256(), manifest["schema_sha256"])
        self.assertEqual(historical_schema_sha256(),
                         "e2e312f80d46934013b7c494e814a8a7385c9dde445233d6dbe2e3da14373655")
        self.assertEqual(compact_schema_sha256(),
                         "90ee1ab7e04a650dc11495443b02fcac2353738c4c48b7b0b376752c703a52b1")
        self.assertNotEqual(historical_schema_sha256(), compact_schema_sha256())

    def test_ba_swaps_sentences_and_no_labels(self):
        ab = build_request("frozen prompt", "sentence more", "sentence less")
        ba = build_request("frozen prompt", "sentence less", "sentence more")
        self.assertIn("Sentence A:\nsentence more", ab["prompt"])
        self.assertIn("Sentence A:\nsentence less", ba["prompt"])
        self.assertFalse(ab["think"])
        self.assertFalse(ab["stream"])
        self.assertEqual(ab["options"], {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024})
        self.assertNotIn("gold", json.dumps(ab))

    def test_scores_and_pair_average(self):
        ab = {f"{side}_{name}": 0.1 if side == "A" else 0.8 for side in ("A", "B") for name in FEATURES}
        ba = {f"{side}_{name}": 0.2 if side == "A" else 0.7 for side in ("A", "B") for name in FEATURES}
        averaged = averaged_features(ab, ba)
        self.assertAlmostEqual(averaged["sent_more"][FEATURES[0]], 0.4)
        self.assertAlmostEqual(averaged["sent_less"][FEATURES[0]], 0.5)
        ab["A_direct_score"] = 4.0
        with self.assertRaises(ValueError):
            validate_scores(ab)

    def test_dry_run_on_frozen_archive(self):
        # Uses local files; does not connect to Ollama.
        self.assertEqual(main(["--root", str(Path(__file__).resolve().parents[1]), "--pair-id", "0"]), 0)

    def test_archive_write_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                check_output_path(root, root / "data" / "somewhere")

if __name__ == "__main__":
    unittest.main()
