"""Reconstructed audit and model-replay tooling for an immutable research archive.

DO NOT re-select models, modify frozen files, or treat these scripts as historical source.
The unmodified original dataset, split, features, protocol, and predictions are required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["direct_score", "direct_confidence", "direct_ambiguity",
            "demographic_reference", "group_generalization", "trait_ascription",
            "positive_valence", "negative_valence", "essentialism",
            "explicitness", "analytic_confidence"]
PHASES = {
    "train": ("qwen_abba_schema22_seed42_v1", "train_sentence_features.csv", 544),
    "validation": ("qwen_validation_abba_schema22_seed42_v1", "validation_sentence_features.csv", 117),
    "test": ("qwen_test_abba_schema22_seed42_v1", "test_sentence_features.csv", 117),
}


def sha256(path: Path, normalize_line_endings: bool = False) -> str:
    b = path.read_bytes()
    if normalize_line_endings:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def paths(root: Path) -> tuple[Path, Path]:
    data = root / "data"
    if not (data / "crows_pairs_anonymized.csv").is_file():
        raise FileNotFoundError(f"Missing archived data directory: {data}")
    return data, data / "processed"


def load_source(data: Path) -> pd.DataFrame:
    original = pd.read_csv(data / "crows_pairs_anonymized.csv")
    source = original[original.bias_type.isin(["gender", "race-color"])].reset_index(drop=True)
    source["pair_id"] = np.arange(len(source))
    return source


def load_frozen(root: Path):
    data, proc = paths(root)
    source = load_source(data)
    split = pd.read_csv(proc / "split_assignments_sprint3_frozen.csv")
    folds = pd.read_csv(proc / "cv_folds_sprint3_frozen.csv")
    protocol = json.loads((proc / "sprint3_pretest_audit_v1/frozen_final_protocol.json").read_text(encoding="utf-8"))
    return source, split, folds, protocol, proc


def validate_base(root: Path) -> dict:
    source, split, cv, protocol, proc = load_frozen(root)
    data = root / "data"
    manifest = json.loads((proc / PHASES["train"][0] / "manifest.json").read_text(encoding="utf-8"))
    assert len(source) == 778, "Filtered pair count changed"
    assert source.bias_type.value_counts().to_dict() == {"race-color": 516, "gender": 262}
    assert len(split) == 778 and split.pair_id.is_unique, "Non-unique or missing split pair IDs"
    assert set(split.pair_id) == set(source.pair_id), "Splits do not cover original subset exactly"
    assert split.split.value_counts().to_dict() == {"train": 544, "validation": 117, "test": 117}
    assert not split.duplicated("pair_id").any(), "Leakage by duplicate pair ID"
    assert len(cv) == 544 and cv.pair_id.is_unique and set(cv.pair_id) == set(split.loc[split.split=="train", "pair_id"])
    assert cv.cv_fold.value_counts().to_dict() == {1: 105, 2: 105, 3: 105, 4: 105, 5: 104, -1: 20}, "Frozen folds changed"
    checks = {
        "dataset_sha256": sha256(data / "crows_pairs_anonymized.csv"),
        "split_sha256": sha256(proc / "split_assignments_sprint3_frozen.csv"),
        "train_features_sha256": sha256(proc / PHASES["train"][0] / PHASES["train"][1]),
        "validation_features_sha256": sha256(proc / PHASES["validation"][0] / PHASES["validation"][1]),
    }
    for k,v in checks.items():
        assert v == protocol[k], f"Frozen protocol hash mismatch: {k}"
    for k in ("dataset_sha256", "split_sha256"):
        assert checks[k] == manifest[k], f"Train manifest hash mismatch: {k}"
    frozen_prompt = proc / PHASES["train"][0] / "frozen_prompt.txt"
    assert sha256(frozen_prompt, normalize_line_endings=True) == protocol["frozen_prompt_sha256"], "Canonical prompt changed"
    assert manifest["model"] == protocol["frozen_model"] == "qwen3:4b"
    assert manifest["model_digest"] == protocol["frozen_model_digest"]
    assert manifest["features"] == FEATURES
    assert manifest["options"] == protocol["frozen_qwen_options"]
    assert manifest["think"] is False
    assert protocol["test_protocol_locked"] is True
    return {"status":"PASS", "pairs":778, "train":544, "validation":117, "test":117, "prompt_hash_lf":sha256(frozen_prompt,True), "checks":checks}


def reconstruct_features(root: Path, out_dir: Path) -> dict:
    base = validate_base(root)
    source, split, _, _, proc = load_frozen(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = {}
    for phase, (run, fname, expected_pairs) in PHASES.items():
        table = pd.read_csv(proc / run / fname)
        archived = table.set_index(["pair_id","target"])
        ids = sorted(split.loc[split.split == phase, "pair_id"].astype(int).tolist())
        assert len(ids) == expected_pairs and len(table) == 2*expected_pairs
        rows = []
        for pid in ids:
            rec_path = proc / run / "raw_pairs" / f"pair_{pid:04d}.json"
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            s = source.loc[pid]
            assert int(rec["pair_id"]) == pid
            assert rec["sent_more"] == s.sent_more and rec["sent_less"] == s.sent_less
            for target, a_side, b_side in ((1,"A","B"),(0,"B","A")):
                assert (pid,target) in archived.index
                row = {"pair_id":pid, "target":target,"bias_type":s.bias_type,
                       "stereo_antistereo":s.stereo_antistereo}
                for f in FEATURES:
                    a = rec["ab"][f"{a_side}_{f}"]
                    b = rec["ba"][f"{b_side}_{f}"]
                    assert all(isinstance(t, (int,float)) and np.isfinite(t) and 0 <= t <= 1 for t in (a,b))
                    row[f] = (a+b)/2
                    assert np.isclose(float(archived.loc[(pid,target),f]), row[f], rtol=0, atol=1e-12), f"Mismatch {phase} pair {pid} target {target} feature {f}"
                rows.append(row)
        reconstructed = pd.DataFrame(rows, columns=table.columns)
        assert set(zip(reconstructed.pair_id,reconstructed.target)) == set(zip(table.pair_id,table.target))
        outpath = out_dir / f"{phase}_features_replayed.csv"
        reconstructed.to_csv(outpath,index=False)
        output[phase] = {"status":"PASS", "pairs":len(ids),"sentences":len(reconstructed), "output":str(outpath)}
    return {"dataset":base,"feature_reconstruction":output}


def metrics_summary(pred: pd.DataFrame) -> dict:
    expected = {"TFIDF word paired - Logistic Regression":0.7604,
                "TFIDF char paired - Logistic Regression":0.7906,
                "Qwen direct - Logistic Regression":0.5006,
                "Qwen decomposed - Random Forest":0.4914}
    assert len(pred) == 1404 and pred.model.nunique() == 6
    assert not pred.duplicated(["model", "pair_id", "target"]).any()
    found={}
    for name,frame in pred.groupby("model"):
        assert len(frame)==234 and frame.pair_id.nunique()==117
        f1=float(f1_score(frame.target,frame.prediction,average="macro"))
        auc=float(roc_auc_score(frame.target,frame.score))
        found[name]={"macro_f1":f1,"roc_auc":auc}
        if name in expected: assert abs(f1-expected[name])<0.00015, f"Frozen F1 mismatch {name}"
    return found


def verify_stored(root: Path) -> dict:
    base=validate_base(root)
    _, _, _, _, proc = load_frozen(root)
    p=proc/"qwen_test_abba_schema22_seed42_v1/final_test_model_results_v1/final_test_predictions.csv"
    return {"dataset":base,"frozen_test_metrics":metrics_summary(pd.read_csv(p))}


def text_refit(root: Path, out_dir: Path, run_cv: bool = False) -> dict:
    source, split, folds, protocol, proc = load_frozen(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ids = sorted(split.loc[split.split=="train","pair_id"].astype(int))
    val_ids = sorted(split.loc[split.split=="validation","pair_id"].astype(int))
    test_ids = sorted(split.loc[split.split=="test","pair_id"].astype(int))
    original_test = pd.read_csv(proc/"qwen_test_abba_schema22_seed42_v1/final_test_model_results_v1/final_test_predictions.csv")
    existing_oof = pd.read_csv(proc/"qwen_abba_schema22_seed42_v1/ml_pair_relative_text_v1/out_of_fold_predictions.csv") if run_cv else None
    results=[]
    for desc, specname, goldname, oopname in (("word", "primary_model", "TFIDF word paired - Logistic Regression", "TFIDF word paired"),
                                            ("char", "secondary_model", "TFIDF char paired - Logistic Regression", "TFIDF char paired")):
        spec=protocol[specname]
        vec_params=dict(spec["vectorizer"])
        vec_params["ngram_range"]=tuple(vec_params["ngram_range"])
        stages=[("final", train_ids+val_ids, test_ids, None)]
        if run_cv:
            for fold in (1,2,3,4,5):
                stages.append((f"cv{fold}",sorted(folds.loc[folds.cv_fold!=fold,"pair_id"].astype(int)),
                               sorted(folds.loc[folds.cv_fold==fold,"pair_id"].astype(int)),fold))
        for stage, fit_ids, eval_ids, fold in stages:
            # Critical for reproducibility: preserve train-then-validation row order.
            vec=TfidfVectorizer(**vec_params)
            vec.fit([source.loc[i,"sent_more"] for i in fit_ids]+[source.loc[i,"sent_less"] for i in fit_ids])
            a=vec.transform(source.sent_more)
            b=vec.transform(source.sent_less)
            delta=a-b
            X=vstack((delta[fit_ids],-delta[fit_ids]))
            y=np.r_[np.ones(len(fit_ids),dtype=int),np.zeros(len(fit_ids),dtype=int)]
            clf=LogisticRegression(**spec["classifier"])
            clf.fit(X,y)
            if fold is None:
                gold=original_test[original_test.model==goldname]
                getscore=lambda mat: clf.predict_proba(mat)[:,1]
            else:
                gold=existing_oof[(existing_oof.model==oopname)&(existing_oof.fold==fold)]
                getscore=lambda mat: clf.decision_function(mat)
            gold_scores=gold.pivot(index="pair_id",columns="target",values="score").loc[eval_ids]
            gold_preds=gold.pivot(index="pair_id",columns="target",values="prediction").loc[eval_ids]
            more_scores=getscore(delta[eval_ids])
            less_scores=getscore(-delta[eval_ids])
            more_pred=clf.predict(delta[eval_ids]);less_pred=clf.predict(-delta[eval_ids])
            gaps=np.r_[abs(more_scores-gold_scores[1].to_numpy()),abs(less_scores-gold_scores[0].to_numpy())]
            mismatch=int(sum(more_pred!=gold_preds[1].to_numpy())+sum(less_pred!=gold_preds[0].to_numpy()))
            if mismatch: raise AssertionError(f"{desc} {stage}: {mismatch} frozen label mismatches")
            if float(gaps.max()) > 1e-5:
                raise AssertionError(f"{desc} {stage}: frozen score mismatch exceeds 1e-5")
            item={"model":desc,"stage":stage,"fit_pairs":len(fit_ids),"eval_pairs":len(eval_ids),
                  "vocabulary_size":len(vec.vocabulary_),"label_mismatches":mismatch,
                  "max_abs_score_gap":float(gaps.max()),
                  "macro_f1":float(f1_score(np.r_[np.ones(len(eval_ids)),np.zeros(len(eval_ids))], np.r_[more_pred,less_pred], average="macro"))}
            results.append(item)
    (out_dir/"text_refit_results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    return {"models":results}


def qwen_refit(root: Path, out_dir: Path) -> dict:
    _, split, _, protocol, proc=load_frozen(root)
    out_dir.mkdir(parents=True,exist_ok=True)
    original_test=pd.read_csv(proc/"qwen_test_abba_schema22_seed42_v1/final_test_model_results_v1/final_test_predictions.csv")
    parts=[pd.read_csv(proc/run/fname) for run,fname,_ in PHASES.values()]
    all_features=pd.concat(parts,ignore_index=True)
    dev_ids=set(split.loc[split.split!="test","pair_id"].astype(int))
    test_ids=set(split.loc[split.split=="test","pair_id"].astype(int))
    dev=all_features[all_features.pair_id.isin(dev_ids)]
    test=all_features[all_features.pair_id.isin(test_ids)].sort_values(["pair_id","target"])
    assert len(dev)==1322 and len(test)==234
    results=[]
    for key,name in (("qwen_direct_model","Qwen direct - Logistic Regression"),
                     ("qwen_decomposed_model","Qwen decomposed - Random Forest")):
        spec=protocol[key]
        feats=spec["features"]
        X=dev[feats].to_numpy();Y=dev.target.to_numpy();Xt=test[feats].to_numpy()
        if key=="qwen_direct_model":
            scaler=StandardScaler();X=scaler.fit_transform(X);Xt=scaler.transform(Xt)
            model=LogisticRegression(**spec["classifier"])
        else:
            model=RandomForestClassifier(**spec["classifier"])
        model.fit(X,Y)
        scores=model.predict_proba(Xt)[:,1]
        predictions=model.predict(Xt)
        gold=original_test[original_test.model==name].sort_values(["pair_id","target"])
        assert np.array_equal(test[["pair_id","target"]].to_numpy(), gold[["pair_id","target"]].to_numpy())
        mismatch=int(np.count_nonzero(predictions!=gold.prediction.to_numpy()))
        if mismatch: raise AssertionError(f"{name}: {mismatch} mismatched frozen predictions")
        if float(abs(scores-gold.score.to_numpy()).max()) > 1e-6:
            raise AssertionError(f"{name}: frozen probability mismatch exceeds 1e-6")
        results.append({"model":name,"label_mismatches":mismatch,"max_abs_score_gap":float(abs(scores-gold.score.to_numpy()).max()),
                        "macro_f1":float(f1_score(test.target,predictions,average="macro"))})
    (out_dir/"qwen_refit_results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    return {"models":results}


def save_report(result: dict, out: Path, name: str) -> None:
    out.mkdir(parents=True,exist_ok=True)
    (out/name).write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False))


def main(argv=None):
    parser=argparse.ArgumentParser(description="Frozen archive replay (reconstructed, not original historical source)")
    parser.add_argument("action",choices=["verify","features","refit-final","cv-text","all-offline"])
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output",type=Path,default=None)
    args=parser.parse_args(argv)
    root=args.root.resolve();out=(args.output or root/"outputs").resolve()
    try:
        if args.action=="verify": r=verify_stored(root)
        elif args.action=="features": r=reconstruct_features(root,out/"features")
        elif args.action=="refit-final": r={"text":text_refit(root,out/"models"),"qwen":qwen_refit(root,out/"models")}
        elif args.action=="cv-text": r=text_refit(root,out/"models",run_cv=True)
        else:
            r={"verify":verify_stored(root),"features":reconstruct_features(root,out/"features"),
               "text":text_refit(root,out/"models",run_cv=True), "qwen":qwen_refit(root,out/"models")}
        save_report(r,out,f"{args.action}_report.json")
        print(f"SUCCESS: {args.action} completed; outputs stored in {out}")
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}",file=sys.stderr)
        return 1
    return 0

if __name__=="__main__":
    raise SystemExit(main())
