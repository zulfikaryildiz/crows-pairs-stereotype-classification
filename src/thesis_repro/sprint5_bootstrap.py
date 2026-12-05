"""Reconstructed pair-cluster bootstrap for Sprint 5 frozen predictions.

This is NEW verification code, not claimed as the original historical bootstrap
implementation. Samples whole paired observations, never individual sentences.
Data and saved experimental results remain immutable. No model training or Ollama.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from thesis_repro.sprint_analysis import (
    WORD, CHAR, ETHICS, TEST, scores, safe_destination, validate_pairs,
)
from thesis_repro.cli import validate_base, load_frozen

METRICS = ("macro_f1", "fpr", "fnr", "pair_ranking")
BASE_SEED = 42


def group_seed(*parts: str) -> int:
    """Independent, stable RNG streams not dependent on dataframe group order."""
    buf = (str(BASE_SEED) + "|" + "|".join(parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(buf).digest()[:8], "little")


def pair_arrays(g: pd.DataFrame) -> dict[str, np.ndarray]:
    """One record per CrowS-Pairs pair; each has two opposing labels."""
    validate_pairs(g, g.pair_id.nunique(), "bootstrap group")
    positive = g.loc[g.target == 1].set_index("pair_id").sort_index()
    negative = g.loc[g.target == 0].set_index("pair_id").sort_index()
    if not positive.index.equals(negative.index):
        raise AssertionError("Pair indices differ across target labels")
    if not positive.bias_type.equals(negative.bias_type):
        raise AssertionError("Bias category differs inside a pair")
    pp = positive.prediction.to_numpy(dtype=np.int8)
    pn = negative.prediction.to_numpy(dtype=np.int8)
    sp = positive.score.to_numpy(dtype=float)
    sn = negative.score.to_numpy(dtype=float)
    credit = np.where(sp > sn, 1., np.where(sp < sn, 0., 0.5))
    return {"tp": (pp == 1).astype(np.int8), "fn": (pp == 0).astype(np.int8),
            "tn": (pn == 0).astype(np.int8), "fp": (pn == 1).astype(np.int8),
            "credit": credit, "ids": positive.index.to_numpy()}


def batch_metrics(pairs: dict[str, np.ndarray], picks: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorised balanced-pair bootstrap; no sentence independently resampled."""
    n = len(pairs["ids"])
    if picks.ndim != 2 or picks.shape[1] != n:
        raise AssertionError("One cluster index per original pair per draw is required")
    tp = pairs["tp"][picks].sum(axis=1).astype(float)
    tn = pairs["tn"][picks].sum(axis=1).astype(float)
    fp = pairs["fp"][picks].sum(axis=1).astype(float)
    fn = pairs["fn"][picks].sum(axis=1).astype(float)
    pos_denom = 2*tp + fp + fn
    neg_denom = 2*tn + fp + fn
    f1_pos = np.divide(2*tp, pos_denom, out=np.zeros_like(tp), where=pos_denom != 0)
    f1_neg = np.divide(2*tn, neg_denom, out=np.zeros_like(tn), where=neg_denom != 0)
    return {"macro_f1": .5*(f1_pos + f1_neg), "fpr": fp/n, "fnr": fn/n,
            "pair_ranking": pairs["credit"][picks].mean(axis=1)}


def bootstrap_group(g: pd.DataFrame, n_resamples: int, *, seed: int) -> dict[str, np.ndarray]:
    if n_resamples < 100:
        raise ValueError("At least 100 bootstrap resamples required")
    pairs = pair_arrays(g)
    n = len(pairs["ids"])
    picks = np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))
    return batch_metrics(pairs, picks)


def interval(samples: np.ndarray) -> tuple[float, float]:
    return tuple(float(x) for x in np.quantile(samples, [0.025, 0.975]))


def orient_test(data_root: Path, proc: Path) -> pd.DataFrame:
    source = pd.read_csv(data_root / "crows_pairs_anonymized.csv")
    source = source.loc[source.bias_type.isin(["gender", "race-color"])].reset_index(drop=True)
    predictions = pd.read_csv(proc / f"{TEST}/final_test_predictions.csv")
    predictions["orientation"] = predictions.pair_id.map(source.stereo_antistereo.to_dict())
    if predictions.orientation.isna().any():
        raise AssertionError("Missing original orientation mapping")
    if set(predictions.orientation) != {"stereo", "antistereo"}:
        raise AssertionError("Unexpected orientation labels")
    for model, frame in predictions.groupby("model"):
        validate_pairs(frame, 117, model)
    return predictions


def compare_point(actual: float, expected: float, desc: str) -> None:
    if not np.isclose(actual, expected, rtol=0, atol=1e-10):
        raise AssertionError(f"{desc}: {actual} differs from frozen {expected}")


def calculate(root: Path, *, n_subgroup: int=5000, n_orientation: int=10000) -> dict:
    validate_base(root)
    data_root = root / "data"
    _, _, _, _, proc = load_frozen(root)
    predictions = orient_test(data_root, proc)
    ref_group = pd.read_csv(proc / f"{ETHICS}/sprint5_subgroup_bootstrap_95ci.csv")
    ref_gap = pd.read_csv(proc / f"{ETHICS}/sprint5_subgroup_gaps_95ci.csv")
    ref_orientation = pd.read_csv(proc / f"{ETHICS}/sprint5_orientation_gap_bootstrap_corrected.csv")
    group_rows, gap_rows, orientation_rows = [], [], []
    all_model_names = set(predictions.model.unique())
    if all_model_names != set(ref_group.model.unique()):
        raise AssertionError("Model sets differ from frozen subgroup table")
    for model in sorted(all_model_names):
        mg = predictions[predictions.model == model]
        sub = {}
        for bias in ("gender", "race-color"):
            g = mg[mg.bias_type == bias]
            pair_n = 39 if bias == "gender" else 78
            validate_pairs(g, pair_n, f"{model}/{bias}")
            current = scores(g)
            draws = bootstrap_group(g, n_subgroup, seed=group_seed("subgroup", model, bias))
            sub[bias] = (current, draws)
            for metric in METRICS:
                ref = ref_group[(ref_group.model == model) & (ref_group.bias_type == bias) &
                                (ref_group.metric == metric)]
                if len(ref) != 1:
                    raise AssertionError("Missing/duplicate frozen subgroup reference")
                r = ref.iloc[0]
                compare_point(current[metric], float(r.estimate), f"{model}/{bias}/{metric}")
                if pair_n != int(r.pairs):
                    raise AssertionError("Frozen subgroup pair count differs")
                lo, hi = interval(draws[metric])
                group_rows.append({"model":model,"bias_type":bias,"metric":metric,
                    "pairs":pair_n,"estimate":current[metric],"ci_lower_new":lo,"ci_upper_new":hi,
                    "ci_lower_frozen":float(r.ci_lower),"ci_upper_frozen":float(r.ci_upper),
                    "max_abs_ci_endpoint_difference":max(abs(lo-float(r.ci_lower)),abs(hi-float(r.ci_upper)))})
        race, gender = sub["race-color"], sub["gender"]
        for metric in METRICS:
            point = race[0][metric] - gender[0][metric]
            diffs = race[1][metric] - gender[1][metric]
            lo, hi = interval(diffs)
            ref = ref_gap[(ref_gap.model == model) & (ref_gap.metric == metric)]
            if len(ref) != 1:
                raise AssertionError("Missing/duplicate frozen subgroup gap")
            r = ref.iloc[0]
            compare_point(point,float(r.difference_race_minus_gender), f"{model}/{metric} gap")
            gap_rows.append({"model":model,"metric":metric,"race_minus_gender":point,
                "ci_lower_new":lo,"ci_upper_new":hi,
                "ci_lower_frozen":float(r.ci_lower),"ci_upper_frozen":float(r.ci_upper),
                "max_abs_ci_endpoint_difference":max(abs(lo-float(r.ci_lower)),abs(hi-float(r.ci_upper)))})

    for model in (WORD, CHAR):
        mg = predictions[predictions.model == model]
        stereo = mg[mg.orientation == "stereo"]
        anti = mg[mg.orientation == "antistereo"]
        validate_pairs(stereo, 96, model+" stereo")
        validate_pairs(anti, 21, model+" antistereo")
        a = scores(stereo)
        b = scores(anti)
        sa = bootstrap_group(stereo,n_orientation,seed=group_seed("orientation",model,"stereo"))
        sb = bootstrap_group(anti,n_orientation,seed=group_seed("orientation",model,"antistereo"))
        for metric in METRICS:
            ref = ref_orientation[(ref_orientation.model == model) & (ref_orientation.metric == metric)]
            if len(ref) != 1:
                raise AssertionError("Missing/duplicate frozen orientation gap")
            r = ref.iloc[0]
            point=a[metric]-b[metric]
            compare_point(point,float(r.stereo_minus_antistereo),f"{model}/{metric} orientation gap")
            lo,hi=interval(sa[metric]-sb[metric])
            orientation_rows.append({"model":model,"metric":metric,"stereo_minus_antistereo":point,
                "ci_lower_new":lo,"ci_upper_new":hi,
                "ci_lower_frozen":float(r.ci_lower),"ci_upper_frozen":float(r.ci_upper),
                "max_abs_ci_endpoint_difference":max(abs(lo-float(r.ci_lower)),abs(hi-float(r.ci_upper)))})

    # This is a new independently seeded bootstrap: check point estimates exactly,
    # report CI discrepancies rather than asserting unknown historical RNG equivalence.
    results={"status":"PASS", "kind":"reconstructed_pair_cluster_percentile_bootstrap",
       "historical_rng_unknown": True, "historical_ci_byte_identity_claimed": False,
       "n_subgroup":n_subgroup,"n_orientation":n_orientation,"base_seed":BASE_SEED,
       "subgroup_ci":group_rows,"subgroup_gap_ci":gap_rows,"orientation_gap_ci":orientation_rows,
       "ci_discrepancy_summary":{
           key:{"rows":len(rows),"maximum_endpoint_difference":float(max(r["max_abs_ci_endpoint_difference"] for r in rows)),
                "mean_endpoint_difference":float(np.mean([r["max_abs_ci_endpoint_difference"] for r in rows]))}
           for key,rows in (("subgroup",group_rows),("subgroup_gap",gap_rows),("orientation_gap",orientation_rows))},
       "note":"Pair-cluster percentile 95% CIs on frozen predictions; test-set post-hoc exploratory. Uncertainty is conditional on these trained classifiers and dataset; it is not model-training variation, causal fairness evidence, or a prospective confirmatory test."}
    return results


def run(root:Path, output:Path, *, n_subgroup:int=5000,n_orientation:int=10000)->dict:
    result=calculate(root,n_subgroup=n_subgroup,n_orientation=n_orientation)
    dest=safe_destination(root,output)
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/"sprint5_bootstrap_replay.json"
    path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return {"status":result["status"],"output":str(path),
        "subgroup_ci_rows":len(result["subgroup_ci"]),
        "group_gap_ci_rows":len(result["subgroup_gap_ci"]),
        "orientation_gap_ci_rows":len(result["orientation_gap_ci"]),
        "ci_discrepancy_summary":result["ci_discrepancy_summary"],
        "historical_rng_unknown":True}


def main(argv=None):
    p=argparse.ArgumentParser(description="Reproduce Sprint 5 pair-cluster bootstrap CIs")
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument("--output",type=Path,default=None)
    args=p.parse_args(argv)
    try:
        root=args.root.resolve()
        output=args.output or (root/"outputs"/"bootstrap")
        print(json.dumps(run(root,output),indent=2,ensure_ascii=False))
    except (ValueError,AssertionError,OSError) as e:
        print(f"FAILED: {e}")
        return 1
    return 0

if __name__=="__main__":
    raise SystemExit(main())
