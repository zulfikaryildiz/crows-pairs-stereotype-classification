"""Bootstrap tests; no fresh inference and no historical source claims."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from thesis_repro.sprint5_bootstrap import batch_metrics, calculate, pair_arrays, run, safe_destination

ROOT=Path(__file__).resolve().parents[1]


class TestBootstrap(unittest.TestCase):
    def test_pair_resample_keeps_both_sentences(self):
        data=pd.DataFrame({"pair_id":[10,10,20,20],"target":[1,0,1,0],
            "bias_type":["gender"]*4,"prediction":[1,0,0,1],"score":[.8,.1,.2,.9]})
        pairs=pair_arrays(data)
        picked=np.array([[0,0],[1,1],[0,1]])
        outputs=batch_metrics(pairs,picked)
        self.assertTrue(np.allclose(outputs["macro_f1"],[1,0,0.5]))
        self.assertTrue(np.allclose(outputs["pair_ranking"],[1,0,.5]))
        self.assertTrue(np.allclose(outputs["fpr"],[0,1,.5]))
        self.assertTrue(np.allclose(outputs["fnr"],[0,1,.5]))

    def test_repeated_calculation_is_deterministic_and_points_match(self):
        a=calculate(ROOT,n_subgroup=200,n_orientation=200)
        b=calculate(ROOT,n_subgroup=200,n_orientation=200)
        self.assertEqual(a,b)
        self.assertEqual(len(a["subgroup_ci"]),48)
        self.assertEqual(len(a["subgroup_gap_ci"]),24)
        self.assertEqual(len(a["orientation_gap_ci"]),8)
        self.assertFalse(a["historical_ci_byte_identity_claimed"])

    def test_write_guard(self):
        with self.assertRaises(ValueError):
            safe_destination(ROOT,ROOT/"data"/"malicious")
        with self.assertRaises(ValueError):
            safe_destination(ROOT,ROOT/"archive"/"malicious")

    def test_report_output_outside_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            result=run(ROOT,Path(temp),n_subgroup=200,n_orientation=200)
            self.assertEqual(result["status"],"PASS")
            self.assertTrue(Path(result["output"]).is_file())

if __name__=="__main__": unittest.main()
