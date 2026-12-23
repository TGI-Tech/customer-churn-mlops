"""Train two models, record both in MLflow and save the better one."""

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import CATEGORICAL, FEATURES, NUMERIC, TARGET, load_customers

MINIMUM_AUC = 0.80  # Do not release a model below this score.
SEED = 42


def build(model):
    prepare = ColumnTransformer(
        [
            ("numbers", StandardScaler(), NUMERIC),
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return make_pipeline(prepare, model)


def best_threshold(y, probability) -> float:
    """Pick the cut-off with the best balance of precision and recall (F1)."""
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(thresholds[f1[:-1].argmax()])


def main(data: str, output: str) -> None:
    df = load_customers(data)
    x_train, x_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=SEED
    )
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=10, random_state=SEED
        ),
    }

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("customer-churn")
    results = {}
    for name, model in candidates.items():
        with mlflow.start_run(run_name=name):
            # Compare models on training data only. The test set is kept for the end.
            probability = cross_val_predict(
                build(model), x_train, y_train, cv=5, method="predict_proba"
            )[:, 1]
            auc = roc_auc_score(y_train, probability)
            threshold = best_threshold(y_train, probability)
            mlflow.log_params({"model": name, "rows": len(x_train), "seed": SEED})
            mlflow.log_metrics({"cv_auc": auc, "threshold": threshold})
            results[name] = (auc, threshold)
            print(f"{name}: cross-validation AUC {auc:.3f}")

    winner = max(results, key=lambda name: results[name][0])
    threshold = results[winner][1]
    pipeline = build(candidates[winner]).fit(x_train, y_train)
    probability = pipeline.predict_proba(x_test)[:, 1]
    predicted = probability >= threshold
    metrics = {
        "model": winner,
        "threshold": round(threshold, 4),
        "test_auc": round(float(roc_auc_score(y_test, probability)), 4),
        "test_precision": round(float(precision_score(y_test, predicted)), 4),
        "test_recall": round(float(recall_score(y_test, predicted)), 4),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
    }

    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, folder / "model.joblib")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))

    with mlflow.start_run(run_name=f"release_{winner}"):
        mlflow.log_params({"model": winner, "threshold": metrics["threshold"]})
        mlflow.log_metrics({k: v for k, v in metrics.items() if k.startswith("test_")})
        mlflow.log_artifacts(output, artifact_path="model")

    print(json.dumps(metrics, indent=2))
    if metrics["test_auc"] < MINIMUM_AUC:
        raise SystemExit(f"Model rejected: AUC is below {MINIMUM_AUC}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/customers.csv")
    parser.add_argument("--output", default="model")
    args = parser.parse_args()
    main(args.data, args.output)
