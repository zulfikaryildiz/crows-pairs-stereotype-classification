"""Offline checks; run with python -m unittest discover -s tests -v."""
from __future__ import annotations
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from thesis_repro.cli import validate_base, load_frozen, PHASES, FEATURES, reconstruct_features, verify_stored

class TestFrozenArchive(unittest.TestCase):
    def test_frozen_metadata(self):
        report=validate_base(ROOT)
        self.assertEqual(report["pairs"],778)
        self.assertEqual(report["test"],117)

    def test_no_pair_id_overlap(self):
        _, splits, folds, _, _=load_frozen(ROOT)
        subsets=[set(splits.loc[splits.split==s,"pair_id"]) for s in ("train","validation","test")]
        self.assertFalse(subsets[0]&subsets[1]);self.assertFalse(subsets[1]&subsets[2]);self.assertFalse(subsets[0]&subsets[2])
        self.assertEqual(len(folds),544)

    def test_all_features_reconstructed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            result=reconstruct_features(ROOT,Path(tmp))
        self.assertEqual(sum(x["sentences"] for x in result["feature_reconstruction"].values()),1556)

    def test_frozen_metrics(self):
        result=verify_stored(ROOT)
        self.assertEqual(len(result["frozen_test_metrics"]),6)

if __name__=="__main__":unittest.main()
