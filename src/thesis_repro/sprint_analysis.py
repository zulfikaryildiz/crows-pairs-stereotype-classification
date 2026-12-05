"""Recalculate Sprint 3–5 descriptive analyses from frozen predictions.

Reconstructed 2026-10-31; NOT the original experiment-generation code.
No model selection, refitting, local Ollama calls or modifications to research inputs.
Outputs are generated only into a separate output directory.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from thesis_repro.cli import FEATURES, load_frozen, validate_base

BASE = "qwen_abba_schema22_seed42_v1"
TEXT = BASE + "/ml_pair_relative_text_v1"
QWEN = BASE + "/ml_cv_baseline_v1"
MASK = BASE + "/ml_demographic_mask_audit_v1"
VAL = "qwen_validation_abba_schema22_seed42_v1/validation_model_results_v1"
TEST = "qwen_test_abba_schema22_seed42_v1/final_test_model_results_v1"
ETHICS = "sprint5_ethics_audit_v1"
WORD = "TFIDF word paired - Logistic Regression"
CHAR = "TFIDF char paired - Logistic Regression"


def near(actual: float, expected: float, where: str, atol: float = 1e-9) -> None:
    if not np.isfinite(actual) or not np.isclose(actual, expected, atol=atol, rtol=0):
        raise AssertionError(f"{where}: recomputed {actual} != archive {expected}")


def safe_destination(root: Path, dest: Path) -> Path:
    root = root.resolve()
    dest = dest.resolve()
    for name in ("data", "archive", "src", "tests", ".git"):
        blocker = (root / name).resolve()
        if dest == blocker or dest.is_relative_to(blocker):
            raise ValueError(f"Refusing to write under immutable/source path: {blocker}")
    return dest


def validate_pairs(df: pd.DataFrame, count: int, desc: str) -> None:
    required = {"pair_id", "target", "score", "prediction", "bias_type"}
    if not required.issubset(df.columns):
        raise AssertionError(f"{desc}: missing {sorted(required-set(df.columns))}")
    if len(df) != count*2 or df.pair_id.nunique() != count:
        raise AssertionError(f"{desc}: unexpected {len(df)} sentences / {df.pair_id.nunique()} pairs")
    if df.duplicated(["pair_id", "target"]).any():
        raise AssertionError(f"{desc}: duplicated sentence identifiers")
    if not df.groupby("pair_id").target.agg(lambda x: set(x)=={0,1}).all():
        raise AssertionError(f"{desc}: pair targets must be 0 and 1")
    if not np.isfinite(df.score).all():
        raise AssertionError(f"{desc}: nonfinite score")
    if not set(df.prediction.unique()).issubset({0,1}):
        raise AssertionError(f"{desc}: invalid labels")


def pair_credits(df: pd.DataFrame) -> np.ndarray:
    a=df.loc[df.target==1, ["pair_id","score"]].set_index("pair_id")["score"]
    b=df.loc[df.target==0, ["pair_id","score"]].set_index("pair_id")["score"]
    if set(a.index) != set(b.index):
        raise AssertionError("Unpaired predictions")
    margins=a.sort_index().to_numpy() - b.sort_index().to_numpy()
    return np.where(margins>0, 1., np.where(margins<0, 0., 0.5))


def scores(df: pd.DataFrame) -> dict:
    if df.empty:
        raise ValueError("Empty group")
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(df.target, df.prediction, labels=[0,1]).ravel())
    credit=pair_credits(df)
    return {"pairs":int(df.pair_id.nunique()),
            "macro_f1":float(f1_score(df.target,df.prediction,average="macro",zero_division=0)),
            "auc":float(roc_auc_score(df.target,df.score)),
            "pair_ranking":float(credit.mean()),
            "sentence_accuracy":float((df.target==df.prediction).mean()),
            "fpr":float(fp/(fp+tn)),"fnr":float(fn/(fn+tp)),
            "TN":tn,"FP":fp,"FN":fn,"TP":tp}


def check_oof_prediction_family(path: Path, model_columns: list[str], model_comparison_path: Path,
                                fold_results_path: Path) -> list[dict]:
    pred=pd.read_csv(path)
    reference=pd.read_csv(model_comparison_path)
    fold_ref=pd.read_csv(fold_results_path)
    found=[]
    for group_key, group in pred.groupby(model_columns, sort=True):
        if not isinstance(group_key,tuple):group_key=(group_key,)
        name=" / ".join(map(str,group_key))
        validate_pairs(group, 524, name)
        row=reference
        for col,k in zip(model_columns, group_key): row=row.loc[row[col]==k]
        if len(row)!=1:raise AssertionError(f"Missing unique reference row: {name}")
        observed=scores(group)
        near(observed["macro_f1"], float(row.iloc[0]["oof_macro_f1"]),name+" pooled macro_f1")
        near(observed["auc"],float(row.iloc[0]["oof_auc"]),name+" pooled AUC")
        for fold in range(1,6):
            sub=group.loc[group.fold==fold]
            validate_pairs(sub, 105 if fold<5 else 104, name+f" fold {fold}")
            ref=fold_ref.loc[fold_ref.fold==fold]
            for col,k in zip(model_columns,group_key):ref=ref.loc[ref[col]==k]
            if len(ref)!=1:raise AssertionError(f"No unique fold reference: {name}/{fold}")
            measured=scores(sub)
            near(measured["macro_f1"],float(ref.iloc[0].macro_f1),name+f" fold {fold} macro_f1")
        found.append({**dict(zip(model_columns,group_key)),**observed,"folds_verified":5})
    return found


def sprint3(proc: Path) -> dict:
    qwen=check_oof_prediction_family(proc/f"{QWEN}/out_of_fold_predictions.csv",["model","representation"],
                        proc/f"{QWEN}/model_comparison.csv",proc/f"{QWEN}/fold_results.csv")
    text=check_oof_prediction_family(proc/f"{TEXT}/out_of_fold_predictions.csv",["model"],
                        proc/f"{TEXT}/model_comparison.csv",proc/f"{TEXT}/fold_results.csv")
    maskpred=pd.read_csv(proc/f"{MASK}/out_of_fold_predictions.csv")
    maskref=pd.read_csv(proc/f"{MASK}/summary.csv")
    masked=[]
    for variant,g in maskpred.groupby("variant"):
        validate_pairs(g,524,variant)
        s=scores(g);row=maskref.loc[maskref.variant==variant]
        if len(row)!=1:raise AssertionError("Missing masked audit reference")
        # Historical summary is mean fold F1, not pooled OOF F1: independently recalc fold mean.
        fold_f1=[scores(g.loc[g.fold==fold])["macro_f1"] for fold in range(1,6)]
        near(float(np.mean(fold_f1)),float(row.iloc[0].cv_macro_f1),f"mask {variant} fold mean")
        masked.append({"variant":variant,**s,"mean_fold_macro_f1":float(np.mean(fold_f1))})
    return {"status":"PASS","qwen_model_representations":qwen,
            "pair_relative_models":text,"identity_masking_exploratory":masked,
            "reproduction_type":"recalculated from saved OOF predictions; no classifier refits for this step"}


def harmonize_model_name(v: str) -> str:
    return v.replace(" — ", " - ")


def phases(proc: Path) -> dict:
    reference=pd.read_csv(proc/"sprint4_mvp_evidence_v1/sprint4_phase_comparison.csv")
    # Cross-validation F1 here uses pooled OOF, not unweighted mean of per-fold metrics.
    oof=pd.read_csv(proc/f"{TEXT}/out_of_fold_predictions.csv")
    val=pd.read_csv(proc/f"{VAL}/validation_predictions.csv")
    test=pd.read_csv(proc/f"{TEST}/final_test_predictions.csv")
    answer=[]
    for label,cname in (("TF-IDF word paired",WORD),("TF-IDF char paired",CHAR)):
        oof_name="TFIDF word paired" if "word" in label else "TFIDF char paired"
        g_oof=oof.loc[oof.model==oof_name]
        g_val=val.loc[val.model.map(harmonize_model_name)==cname]
        g_test=test.loc[test.model==cname]
        for nm,group,n in (("oof",g_oof,524),("validation",g_val,117),("test",g_test,117)):
            validate_pairs(group,n,f"{label}/{nm}")
        r=reference.loc[reference.model==label]
        if len(r)!=1:raise AssertionError("Expected one Sprint4 phase reference")
        r=r.iloc[0]
        metrics={"oof":scores(g_oof),"validation":scores(g_val),"test":scores(g_test)}
        for k,computed,want in (("CV",metrics["oof"]["macro_f1"],r.cv_oof_macro_f1_reported),
                                ("validation",metrics["validation"]["macro_f1"],r.validation_macro_f1),
                                ("test",metrics["test"]["macro_f1"],r.test_macro_f1_frozen),
                                ("validation AUC",metrics["validation"]["auc"],r.validation_auc),
                                ("test AUC",metrics["test"]["auc"],r.test_auc_frozen)):
            near(computed,float(want),f"{label} {k}",atol=5e-5 if k=="CV" else 1e-9)
        answer.append({"model":label,"role":r.final_role,**metrics})
    return {"status":"PASS","stage_models":answer,
            "test_usage":"read-only audit of frozen test results; no test-informed selection"}


def feature_ties(proc: Path) -> list[dict]:
    frames=[("Training",proc/f"{BASE}/train_sentence_features.csv"),
            ("Validation",proc/"qwen_validation_abba_schema22_seed42_v1/validation_sentence_features.csv"),
            ("Test",proc/"qwen_test_abba_schema22_seed42_v1/test_sentence_features.csv")]
    ref=pd.read_csv(proc/"sprint4_mvp_evidence_v1/sprint4_feature_discriminability.csv")
    rows=[]
    for name,location in frames:
        f=pd.read_csv(location)
        assert f.pair_id.nunique()*2==len(f)
        a=f.loc[f.target==1].set_index("pair_id").sort_index()[FEATURES].to_numpy()
        b=f.loc[f.target==0].set_index("pair_id").sort_index()[FEATURES].to_numpy()
        ties=int(np.all(np.isclose(a,b,rtol=0,atol=1e-12),axis=1).sum())
        reference=ref.loc[ref.split==name].iloc[0]
        assert ties==int(reference.identical_vectors),f"{name}: tie count mismatch"
        rows.append({"split":name,"pairs":len(a),"identical_vectors":ties,"fraction_identical":ties/len(a)})
    return rows


def grouped_test_metrics(proc:Path) -> dict:
    source=pd.read_csv(proc.parent/"crows_pairs_anonymized.csv")
    source=source[source.bias_type.isin(["gender","race-color"])].reset_index(drop=True)
    test=pd.read_csv(proc/f"{TEST}/final_test_predictions.csv")
    ref=pd.read_csv(proc/f"{ETHICS}/sprint5_orientation_by_bias_corrected.csv")
    # original labels are CrowS-Pairs orientation metadata, not predicted model class
    mapping=source.set_index(source.index).stereo_antistereo.to_dict()
    test["orientation"]=test.pair_id.map(mapping)
    if test.orientation.isna().any():raise AssertionError("Missing orientation")
    output=[]
    for model,g in test.groupby("model"):
        for orient, g_o in g.groupby("orientation"):
            if orient not in ("stereo","antistereo"):
                raise AssertionError(f"Unexpected orientation: {orient}")
            for bias,filtered in [("ALL",g_o)]+list(g_o.groupby("bias_type")):
                metrics=scores(filtered)
                gold=ref.loc[(ref.model==model)&(ref.orientation==orient)&(ref.bias_type==bias)]
                if len(gold)!=1:raise AssertionError(f"Reference missing: {model} {orient} {bias}")
                old=gold.iloc[0]
                for key in ("macro_f1","sentence_accuracy","pair_ranking","fpr","fnr"):
                    near(metrics[key],float(old[key]),f"{model}/{orient}/{bias}/{key}")
                for key in ("pairs","TN","FP","FN","TP"):
                    assert metrics[key]==int(old[key]),f"{model}/{orient}/{bias}/{key} mismatch"
                output.append({"model":model,"orientation":orient,"bias_type":bias,**metrics})
    gaps=[]
    for model in (WORD,CHAR):
        stereo=next(r for r in output if r["model"]==model and r["orientation"]=="stereo" and r["bias_type"]=="ALL")
        anti=next(r for r in output if r["model"]==model and r["orientation"]=="antistereo" and r["bias_type"]=="ALL")
        gaps.append({"model":model,"stereo_minus_antistereo_macro_f1":stereo["macro_f1"]-anti["macro_f1"],
                    "stereo_minus_antistereo_pair_ranking":stereo["pair_ranking"]-anti["pair_ranking"]})
    refgap=pd.read_csv(proc/f"{ETHICS}/sprint5_orientation_gap_bootstrap_corrected.csv")
    for g in gaps:
        for metric in ("macro_f1","pair_ranking"):
            rr=refgap.loc[(refgap.model==g["model"]) & (refgap.metric==metric)].iloc[0]
            near(g[f"stereo_minus_antistereo_{metric}"],float(rr.stereo_minus_antistereo),g["model"]+" orientation gap")
    return {"status":"PASS","orientation_bias_subgroups":output,"orientation_gaps":gaps,
            "important":"Archived bootstrap CIs are not regenerated by this check; only frozen point estimates are verified."}


def run(root:Path, output:Path) -> dict:
    validate_base(root)
    _, _, _, _, proc=load_frozen(root)
    output=safe_destination(root,output)
    result={"tool":"sprint_analysis_v1","replay_only":True,
            "sprint3":sprint3(proc),"sprint4":phases(proc),
            "sprint4_qwen_ties":feature_ties(proc),"sprint5":grouped_test_metrics(proc),
            "not_yet_independently_replayed":["Historical Qwen inference with original schema bytes",
              "Full nonlexical CV classifier training source", "Sprint5 bootstrap confidence intervals",
              "All exploratory stratification/standardized sensitivity scripts"]}
    output.mkdir(parents=True,exist_ok=True)
    filepath=output/"sprint3_5_replay_report.json"
    filepath.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return {"status":"PASS","report_path":str(filepath),
            "sprint3_qwen":len(result["sprint3"]["qwen_model_representations"]),
            "sprint3_pair_relative":len(result["sprint3"]["pair_relative_models"]),
            "sprint3_masking_variants":len(result["sprint3"]["identity_masking_exploratory"]),
            "sprint4_models":len(result["sprint4"]["stage_models"]),
            "sprint5_orientation_groups":len(result["sprint5"]["orientation_bias_subgroups"]),
            "sprint4_tie_counts":len(result["sprint4_qwen_ties"]) }


def main(argv=None):
    parser=argparse.ArgumentParser(description="Replay frozen Sprint 3–5 metrics, no inference")
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output",type=Path,default=None)
    args=parser.parse_args(argv)
    root=args.root.resolve()
    output=args.output or (root/"outputs"/"sprint_analysis")
    try:
        result=run(root,output)
        print(json.dumps(result,indent=2,ensure_ascii=False))
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}",file=sys.stderr)
        return 1
    return 0

if __name__=="__main__":raise SystemExit(main())
