"""Evaluate a saved CEAS-trained model on a separate, unseen labeled CSV.

The independent CSV must use the same columns as the prepared dataset:
label, label_num, text. It must not be used for training or model selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from train_and_evaluate import EXPECTED_DATASET_FILENAME, load_data, sha256_file


def evaluate(model_path: Path, training_data: Path, independent_data: Path, output: Path) -> dict:
    if training_data.name != EXPECTED_DATASET_FILENAME:
        raise ValueError(f"Training data must be named {EXPECTED_DATASET_FILENAME}.")
    if not training_data.exists() or not independent_data.exists() or not model_path.exists():
        raise FileNotFoundError("Training data, independent test data, and model file must all exist.")

    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("The model file is not a supported project model bundle.")
    if bundle.get("dataset_sha256") != sha256_file(training_data):
        raise ValueError("The saved model was not trained from the supplied CEAS dataset.")

    train_frame = load_data(training_data)
    test_frame = load_data(independent_data)
    train_texts = set(train_frame["normalized_text"])
    test_normalized = test_frame["normalized_text"]
    keep = ~test_normalized.isin(train_texts)
    removed_overlap = int((~keep).sum())
    test_frame = test_frame.loc[keep].reset_index(drop=True)

    if test_frame.empty:
        raise ValueError("No independent messages remain after removing overlap with CEAS.")
    if test_frame["label_num"].nunique() != 2:
        raise ValueError("The independent test set must contain both HAM and SPAM examples.")

    model = bundle["model"]
    y_true = test_frame["label_num"]
    y_pred = model.predict(test_frame["text"])
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(test_frame["text"])[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(test_frame["text"])
    else:
        scores = y_pred

    metrics = {
        "model_name": str(bundle.get("name", "Unknown")),
        "training_dataset": training_data.name,
        "independent_dataset": independent_data.name,
        "independent_test_records": int(len(test_frame)),
        "overlapping_records_removed": removed_overlap,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }

    output.mkdir(parents=True, exist_ok=True)
    (output / "independent_test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (output / "independent_test_report.txt").write_text(
        classification_report(
            y_true, y_pred, labels=[0, 1], target_names=["HAM", "SPAM"],
            digits=4, zero_division=0,
        ),
        encoding="utf-8",
    )
    pd.DataFrame([metrics]).to_csv(output / "independent_test_metrics.csv", index=False)
    print(json.dumps(metrics, indent=2))
    print("\\n" + (output / "independent_test_report.txt").read_text(encoding="utf-8"))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("model_output/best_model.joblib"))
    parser.add_argument("--training-data", type=Path, default=Path(EXPECTED_DATASET_FILENAME))
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("model_output"))
    args = parser.parse_args()
    evaluate(args.model, args.training_data, args.test_data, args.output)


if __name__ == "__main__":
    main()
