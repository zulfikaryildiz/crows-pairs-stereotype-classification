"""Offline replay verification; no model training, mutation or Ollama."""
from __future__ import annotations
import tempfile
import unittest
from pathlib import Path

from thesis_repro.sprint_analysis import (feature_ties, grouped_test_metrics, phases,
                                          safe_destination, sprint3, run)
from thesis_repro.cli import load_frozen

ROOT=Path(__file__).resolve().parents[1]

class TestSprintAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _,_,_,_,cls.proc=load_frozen(ROOT)

    def test_sprint3_oof_and_masking(self):
        r=sprint3(self.proc)
        self.assertEqual(r['status'],'PASS')
        self.assertEqual(len(r['qwen_model_representations']),9)
        self.assertEqual(len(r['pair_relative_models']),6)
        self.assertEqual(len(r['identity_masking_exploratory']),2)

    def test_sprint4_phases(self):
        result=phases(self.proc)
        self.assertEqual(result['status'],'PASS')
        self.assertEqual(len(result['stage_models']),2)

    def test_sprint4_feature_ties(self):
        ties=feature_ties(self.proc)
        self.assertEqual([x['identical_vectors'] for x in ties],[450,94,97])

    def test_sprint5_orientation_and_bias(self):
        r=grouped_test_metrics(self.proc)
        self.assertEqual(r['status'],'PASS')
        self.assertEqual(len(r['orientation_bias_subgroups']),36)
        self.assertEqual(len(r['orientation_gaps']),2)

    def test_write_guard(self):
        with self.assertRaises(ValueError):safe_destination(ROOT,ROOT/'data'/'dont-write')
        with self.assertRaises(ValueError):safe_destination(ROOT,ROOT/'src'/'dont-write')

    def test_output_report(self):
        with tempfile.TemporaryDirectory() as td:
            r=run(ROOT,Path(td))
            self.assertEqual(r['status'],'PASS')
            self.assertTrue(Path(r['report_path']).is_file())

if __name__=='__main__':unittest.main()
