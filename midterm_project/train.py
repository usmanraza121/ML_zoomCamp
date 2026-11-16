"""Tune three model families, choose a validation threshold, and save one model."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from joblib import parallel_backend
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from common import DATA_PATH, FEATURES, PROJECT_DIR, RANDOM_STATE, load_data, make_pipeline, split_data


def candidate_models():
    """Small, explicit grids; a linear model and two tree-based models."""
    return {
        "logistic_regression": (
            LogisticRegression(solver="liblinear", max_iter=2000, random_state=RANDOM_STATE, n_jobs=1),
            True,
            {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            False,
            {"model__max_depth": [3, 5, 10, None], "model__min_samples_leaf": [5, 20, 50]},
        ),
        "random_forest": (
            RandomForestClassifier(class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=1),
            False,
            {"model__n_estimators": [100, 200], "model__max_depth": [10, None], "model__min_samples_leaf": [2, 10]},
        ),
    }


def score_predictions(y, probabilities, threshold=0.5):
    predictions = np.asarray(probabilities) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y, probabilities)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp), "false_negative": int(fn), "true_positive": int(tp)},
    }


def choose_threshold(y, probabilities):
    """Maximize validation F1; prefer the higher threshold in an exact tie."""
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    best = int(np.flatnonzero(f1 == f1.max())[-1])
    table = pd.DataFrame({"threshold": thresholds, "precision": precision, "recall": recall, "f1": f1})
    table["selected"] = False
    table.loc[best, "selected"] = True
    return float(thresholds[best]), table


def save_diagnostics(y_test, probabilities, threshold, importance, reports):
    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.step(recall, precision, where="post", label="Selected model")
    ax.axhline(y_test.mean(), color="gray", linestyle="--", label="Purchase prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall: held-out test set", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports / "precision_recall_curve.png", dpi=140)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label="Selected model")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random ranking")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC: held-out test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports / "roc_curve.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, probabilities >= threshold, display_labels=["No purchase", "Purchase"], ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Held-out test; threshold = {threshold:.3f}")
    fig.tight_layout()
    fig.savefig(reports / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    ordered = importance.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(ordered.feature, ordered.importance_mean, xerr=ordered.importance_std, capsize=2)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set(xlabel="Decrease in average precision after shuffling", title="Permutation importance: validation set")
    fig.tight_layout()
    fig.savefig(reports / "feature_importance.png", dpi=140)
    plt.close(fig)


def run_training(data_path=DATA_PATH, output_dir=PROJECT_DIR):
    data_path, output_dir = Path(data_path), Path(output_dir)
    reports, artifacts = output_dir / "reports", output_dir / "artifacts"
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(data_path)
    data = load_data(data_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(data)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    candidates = candidate_models()
    fitted, validation_probabilities, model_details = {}, {}, {}
    comparison_rows, tuning_rows = [], []

    baseline = make_pipeline(DummyClassifier(strategy="prior"))
    baseline.fit(X_train, y_train)
    baseline_validation = score_predictions(y_val, baseline.predict_proba(X_val)[:, 1])
    comparison_rows.append({"model": "dummy_prior", "cv_average_precision": None, "cv_roc_auc": None,
                            "validation_average_precision": baseline_validation["average_precision"],
                            "validation_roc_auc": baseline_validation["roc_auc"], "validation_f1_at_0_5": baseline_validation["f1"], "best_params": "{}"})

    # Threads avoid spawning extra interpreter processes; cap nested BLAS threads.
    with parallel_backend("threading"), threadpool_limits(limits=1):
        for name, (estimator, scale, grid) in candidates.items():
            print(f"Tuning {name} ...", flush=True)
            search = GridSearchCV(make_pipeline(estimator, scale_numeric=scale), grid,
                                  scoring={"average_precision": "average_precision", "roc_auc": "roc_auc"},
                                  refit="average_precision", cv=cv, n_jobs=2, pre_dispatch=2, error_score="raise")
            started = perf_counter()
            search.fit(X_train, y_train)
            probabilities = search.best_estimator_.predict_proba(X_val)[:, 1]
            val_scores = score_predictions(y_val, probabilities)
            index, results = search.best_index_, search.cv_results_
            fitted[name], validation_probabilities[name] = search.best_estimator_, probabilities
            model_details[name] = {"best_params": search.best_params_, "validation_at_0_5": val_scores,
                                   "cv_average_precision": float(results["mean_test_average_precision"][index]),
                                   "cv_roc_auc": float(results["mean_test_roc_auc"][index]), "fit_seconds": perf_counter() - started}
            comparison_rows.append({"model": name, "cv_average_precision": model_details[name]["cv_average_precision"],
                                    "cv_roc_auc": model_details[name]["cv_roc_auc"],
                                    "validation_average_precision": val_scores["average_precision"],
                                    "validation_roc_auc": val_scores["roc_auc"], "validation_f1_at_0_5": val_scores["f1"],
                                    "best_params": json.dumps(search.best_params_, sort_keys=True)})
            for i, params in enumerate(results["params"]):
                tuning_rows.append({"model": name, "parameters": json.dumps(params, sort_keys=True),
                                    "mean_average_precision": float(results["mean_test_average_precision"][i]),
                                    "std_average_precision": float(results["std_test_average_precision"][i]),
                                    "mean_roc_auc": float(results["mean_test_roc_auc"][i]),
                                    "std_roc_auc": float(results["std_test_roc_auc"][i]),
                                    "rank_average_precision": int(results["rank_test_average_precision"][i])})

        selected_name = max(fitted, key=lambda name: model_details[name]["validation_at_0_5"]["average_precision"])
        selected = fitted[selected_name]
        threshold, thresholds = choose_threshold(y_val, validation_probabilities[selected_name])
        permutation = permutation_importance(selected, X_val, y_val, scoring="average_precision", n_repeats=5, random_state=RANDOM_STATE, n_jobs=2)

    importance = pd.DataFrame({"feature": FEATURES, "importance_mean": permutation.importances_mean,
                               "importance_std": permutation.importances_std}).sort_values("importance_mean", ascending=False)
    # Freeze the model and threshold before this one held-out evaluation per run.
    test_probabilities = selected.predict_proba(X_test)[:, 1]
    test_scores = score_predictions(y_test, test_probabilities, threshold)
    test_baseline = score_predictions(y_test, baseline.predict_proba(X_test)[:, 1])
    data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    split_counts = {name: {"rows": len(y), "positive_rows": int(y.sum()), "positive_rate": float(y.mean())}
                    for name, y in [("train", y_train), ("validation", y_val), ("test", y_test)]}
    versions = {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    metadata = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "data_sha256": data_hash,
                "random_state": RANDOM_STATE, "excluded_features": ["PageValues"], "refit_on_validation": False,
                "split_counts": split_counts, "best_params": model_details[selected_name]["best_params"], "versions": versions}
    joblib.dump({"pipeline": selected, "threshold": threshold, "model_name": selected_name,
                 "features": FEATURES, "metadata": metadata}, artifacts / "model.joblib")

    comparison = pd.DataFrame(comparison_rows).sort_values("validation_average_precision", ascending=False)
    comparison["selected"] = comparison.model.eq(selected_name)
    comparison.to_csv(reports / "model_comparison.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(reports / "tuning_results.csv", index=False)
    thresholds.to_csv(reports / "thresholds.csv", index=False)
    importance.to_csv(reports / "feature_importance.csv", index=False)
    metrics = {
        "generated_at_utc": metadata["created_at_utc"],
        "data": {"path": data_path.name, "sha256": data_hash, "raw_rows": len(raw), "rows_after_cleaning": len(data),
                 "duplicates_removed": len(raw) - len(data), "missing_cells": int(raw.isna().sum().sum()),
                 "features": FEATURES, "excluded_features": ["PageValues"], "target": "Revenue"},
        "split": {"strategy": "Stratified 60/20/20", "random_state": RANDOM_STATE, **split_counts},
        "cross_validation": {"folds": 3, "shuffle": True, "random_state": RANDOM_STATE,
                             "primary_metric": "average_precision", "training_partition_only": True,
                             "parameter_grids": {name: spec[2] for name, spec in candidates.items()}},
        "models": model_details,
        "selection": {"model_name": selected_name, "criterion": "Highest validation average precision",
                      "threshold": threshold, "threshold_criterion": "Highest validation F1; higher threshold wins exact ties",
                      "refit_on_validation": False},
        "validation_selected_threshold": score_predictions(y_val, validation_probabilities[selected_name], threshold),
        "test": test_scores, "test_baseline": test_baseline, "artifact": "artifacts/model.joblib", "versions": versions,
    }
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    save_diagnostics(y_test, test_probabilities, threshold, importance, reports)
    print(f"Selected {selected_name}; validation threshold {threshold:.4f}", flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR)
    args = parser.parse_args()
    results = run_training(args.data, args.output_dir)
    print(json.dumps({"selection": results["selection"], "test": results["test"]}, indent=2))
