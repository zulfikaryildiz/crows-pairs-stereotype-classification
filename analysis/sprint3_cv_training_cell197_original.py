
import time
import json
import hashlib
import warnings

import numpy as np
import pandas as pd
import sklearn

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.exceptions import ConvergenceWarning

# -------------------------------------------------------
# 1. Frozen representations
# -------------------------------------------------------

REPRESENTATIONS = {
    "direct": DIRECT,
    "decomposed": DECOMPOSED
}

MODELS = [
    "Logistic Regression",
    "RBF-SVM",
    "Random Forest",
    "MLP"
]

def create_model(name):

    if name == "Dummy":
        return DummyClassifier(
            strategy="stratified",
            random_state=42
        )

    if name == "Logistic Regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=3000,
                random_state=42
            )
        )

    if name == "RBF-SVM":
        return make_pipeline(
            StandardScaler(),
            SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale"
            )
        )

    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=2
        )

    if name == "MLP":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                activation="relu",
                solver="lbfgs",
                alpha=0.01,
                max_iter=500,
                random_state=42
            )
        )

    raise ValueError(f"Unknown model: {name}")

def get_score(model, X):

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    return model.decision_function(X)

def pair_ranking_accuracy(frame):
    scores = frame.pivot(
        index="pair_id",
        columns="target",
        values="score"
    )

    assert scores[[0, 1]].notna().all().all()

    margin = scores[1] - scores[0]

    wins = (margin > 1e-12).sum()
    ties = (margin.abs() <= 1e-12).sum()

    return (wins + 0.5 * ties) / len(scores)

# -------------------------------------------------------
# 2. Training and evaluation
# -------------------------------------------------------

fold_records = []
prediction_records = []

experiments = [
    ("baseline", "Dummy", DIRECT)
]

for representation, features in REPRESENTATIONS.items():
    for model_name in MODELS:
        experiments.append(
            (representation, model_name, features)
        )

print("=" * 65)
print("SPRINT 3 — FIVE-FOLD MODEL COMPARISON")
print("=" * 65)

for experiment_number, (
    representation, model_name, features
) in enumerate(experiments, 1):

    print(
        f"\n[{experiment_number}/{len(experiments)}] "
        f"{model_name} — {representation}",
        flush=True
    )

    for fold in range(1, 6):

        # All development examples stay on training side
        train_mask = train_df["cv_fold"] != fold
        test_mask = train_df["cv_fold"] == fold

        training = train_df.loc[train_mask]
        evaluation = train_df.loc[test_mask]

        assert set(training["pair_id"]).isdisjoint(
            set(evaluation["pair_id"])
        )

        assert not (evaluation["cv_fold"] == -1).any()

        X_train = training[features].to_numpy(dtype=float)
        y_train = training["target"].to_numpy(dtype=int)

        X_eval = evaluation[features].to_numpy(dtype=float)
        y_eval = evaluation["target"].to_numpy(dtype=int)

        model = create_model(model_name)

        started = time.perf_counter()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)

            model.fit(X_train, y_train)

        convergence_warnings = sum(
            issubclass(w.category, ConvergenceWarning)
            for w in caught
        )

        train_predictions = model.predict(X_train)
        predictions = model.predict(X_eval)

        scores = np.asarray(
            get_score(model, X_eval),
            dtype=float
        )

        assert np.isfinite(scores).all()

        duration = time.perf_counter() - started

        fold_prediction = evaluation[
            ["pair_id", "target", "bias_type"]
        ].copy()

        fold_prediction["score"] = scores
        fold_prediction["prediction"] = predictions
        fold_prediction["model"] = model_name
        fold_prediction["representation"] = representation
        fold_prediction["fold"] = fold

        pair_accuracy = pair_ranking_accuracy(
            fold_prediction
        )

        fold_records.append({
            "model": model_name,
            "representation": representation,
            "fold": fold,
            "train_pairs": training["pair_id"].nunique(),
            "eval_pairs": evaluation["pair_id"].nunique(),
            "train_macro_f1": f1_score(
                y_train, train_predictions,
                average="macro", zero_division=0
            ),
            "macro_f1": f1_score(
                y_eval, predictions,
                average="macro", zero_division=0
            ),
            "accuracy": accuracy_score(
                y_eval, predictions
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_eval, predictions
            ),
            "precision": precision_score(
                y_eval, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_eval, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(
                y_eval, scores
            ),
            "pair_rank_accuracy": pair_accuracy,
            "fit_seconds": round(duration, 2),
            "convergence_warnings": convergence_warnings
        })

        prediction_records.append(fold_prediction)

        print(
            f"  Fold {fold}: "
            f"Macro-F1={fold_records[-1]['macro_f1']:.3f}, "
            f"AUC={fold_records[-1]['roc_auc']:.3f}, "
            f"Pair-ranking={pair_accuracy:.3f}",
            flush=True
        )

# -------------------------------------------------------
# 3. Collect out-of-fold results
# -------------------------------------------------------

fold_results = pd.DataFrame(fold_records)

oof_predictions = pd.concat(
    prediction_records,
    ignore_index=True
)

assert len(fold_results) == 9 * 5

for (representation, model_name), group in (
    oof_predictions.groupby(["representation", "model"])
):
    assert len(group) == 1048
    assert group["pair_id"].nunique() == 524

summary = fold_results.groupby(
    ["representation", "model"],
    as_index=False
).agg(
    cv_macro_f1_mean=("macro_f1", "mean"),
    cv_macro_f1_std=("macro_f1", "std"),
    cv_auc_mean=("roc_auc", "mean"),
    cv_auc_std=("roc_auc", "std"),
    cv_pair_rank_mean=("pair_rank_accuracy", "mean"),
    train_macro_f1_mean=("train_macro_f1", "mean"),
    convergence_warnings=("convergence_warnings", "sum")
)

summary["train_cv_f1_gap"] = (
    summary["train_macro_f1_mean"]
    - summary["cv_macro_f1_mean"]
)

# Overall out-of-fold evaluation
oof_summaries = []
subgroup_summaries = []

for (representation, model_name), group in (
    oof_predictions.groupby(["representation", "model"])
):

    y = group["target"].to_numpy()
    pred = group["prediction"].to_numpy()
    scores = group["score"].to_numpy()

    oof_summaries.append({
        "representation": representation,
        "model": model_name,
        "oof_macro_f1": f1_score(
            y, pred, average="macro", zero_division=0
        ),
        "oof_accuracy": accuracy_score(y, pred),
        "oof_auc": roc_auc_score(y, scores),
        "oof_pair_rank_accuracy":
            pair_ranking_accuracy(group)
    })

    for subgroup, part in group.groupby("bias_type"):

        tn, fp, fn, tp = confusion_matrix(
            part["target"],
            part["prediction"],
            labels=[0, 1]
        ).ravel()

        subgroup_summaries.append({
            "representation": representation,
            "model": model_name,
            "bias_type": subgroup,
            "pairs": part["pair_id"].nunique(),
            "macro_f1": f1_score(
                part["target"],
                part["prediction"],
                average="macro",
                zero_division=0
            ),
            "fpr": fp / (fp + tn) if fp + tn else np.nan,
            "fnr": fn / (fn + tp) if fn + tp else np.nan,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        })

oof_summary = pd.DataFrame(oof_summaries)
subgroup_summary = pd.DataFrame(subgroup_summaries)

summary = summary.merge(
    oof_summary,
    on=["representation", "model"],
    validate="one_to_one"
)

summary = summary.sort_values(
    "oof_macro_f1",
    ascending=False
)

# -------------------------------------------------------
# 4. Qwen-only direct-score baseline
# -------------------------------------------------------

eligible = train_df[
    train_df["cv_fold"].between(1, 5)
].copy()

qwen_reference = eligible[
    ["pair_id", "target", "direct_score"]
].rename(columns={"direct_score": "score"})

print("\n========== QWEN-ONLY REFERENCE ==========")
print(
    "Direct-score ROC-AUC:",
    round(
        roc_auc_score(
            qwen_reference["target"],
            qwen_reference["score"]
        ), 4
    )
)
print(
    "Direct-score pair ranking (ties = 0.5):",
    round(pair_ranking_accuracy(qwen_reference), 4)
)

# -------------------------------------------------------
# 5. Results
# -------------------------------------------------------

print("\n" + "=" * 65)
print("MODEL RESULTS — FROZEN FIVE-FOLD CV")
print("=" * 65)

print(
    summary[
        [
            "representation",
            "model",
            "cv_macro_f1_mean",
            "cv_macro_f1_std",
            "oof_macro_f1",
            "oof_auc",
            "oof_pair_rank_accuracy",
            "train_cv_f1_gap",
            "convergence_warnings"
        ]
    ].round(4).to_string(index=False)
)

print("\n========== SUBGROUP ERRORS ==========")
print(
    subgroup_summary.round(4).to_string(index=False)
)

# -------------------------------------------------------
# 6. Save reproducible outputs
# -------------------------------------------------------

fold_results.to_csv(
    ML_DIR / "fold_results.csv", index=False
)

oof_predictions.to_csv(
    ML_DIR / "out_of_fold_predictions.csv",
    index=False
)

summary.to_csv(
    ML_DIR / "model_comparison.csv",
    index=False
)

subgroup_summary.to_csv(
    ML_DIR / "subgroup_errors.csv",
    index=False
)

def file_sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

experiment_manifest = {
    "experiment": "sprint3_fixed_baseline_cv_v1",
    "sklearn_version": sklearn.__version__,
    "features_sha256": file_sha256(FEATURE_PATH),
    "cv_folds_sha256": file_sha256(CV_PATH),
    "folds": 5,
    "scored_pairs": 524,
    "development_pairs_training_only": 20,
    "models": MODELS,
    "representations": REPRESENTATIONS,
    "seed": 42,
    "selection_note": (
        "Initial fixed-parameter CV comparison; "
        "no validation or test set used."
    )
}

(ML_DIR / "experiment_manifest.json").write_text(
    json.dumps(
        experiment_manifest, indent=2
    ),
    encoding="utf-8"
)

print("\nALL CV RESULTS SAVED")
print("Output:", ML_DIR)
print("No Qwen calls were performed.")
