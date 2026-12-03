#!/usr/bin/env python3
"""Evaluate the frozen selected pipeline on the held-out Dry Bean test rows."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys
from zoneinfo import ZoneInfo

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC


CLASS_COLUMN = "Class"
EXPECTED_MODEL_SHA256 = (
    "9a1aec37ad3d569351f758dff451248405765de1f50197fa77b38274d5e6b4b6"
)
EXPECTED_TRAIN_ROWS = 10_834
EXPECTED_TEST_ROWS = 2_709
EXPECTED_FEATURE_COUNT = 16
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed" / "dry_bean_clean.csv"
ASSIGNMENTS = PROJECT_ROOT / "results" / "split_assignments.csv"
MODEL_PATH = PROJECT_ROOT / "results" / "models" / "selected_pipeline.joblib"
MODEL_METADATA = PROJECT_ROOT / "results" / "modeling_selected_model.json"
MODELING_SETTINGS = PROJECT_ROOT / "results" / "modeling_settings.csv"
TUNED_SUMMARY = PROJECT_ROOT / "results" / "modeling_tuned_summary.csv"
RESULTS_DIR = PROJECT_ROOT / "results"


class TestEvaluationError(Exception):
    """An expected validation or evaluation error."""


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, object]:
    """Read a JSON object with a clear error."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TestEvaluationError(f"Could not read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TestEvaluationError(f"Expected a JSON object in {path}.")
    return value


def write_json(path: Path, value: dict[str, object]) -> None:
    """Write stable JSON."""
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def validate_inputs() -> dict[str, object]:
    """Validate the frozen model, clean data, split, and test matrix."""
    for path in (
        PROCESSED_DATA,
        ASSIGNMENTS,
        MODEL_PATH,
        MODEL_METADATA,
        MODELING_SETTINGS,
        TUNED_SUMMARY,
    ):
        if not path.exists():
            raise TestEvaluationError(f"Required file not found: {path}")

    model_hash = sha256_file(MODEL_PATH)
    if model_hash != EXPECTED_MODEL_SHA256:
        raise TestEvaluationError(
            "Selected pipeline hash does not match the expected frozen model. "
            f"Expected {EXPECTED_MODEL_SHA256}, found {model_hash}."
        )

    model_metadata = read_json(MODEL_METADATA)
    feature_columns = list(model_metadata.get("feature_columns", []))
    if len(feature_columns) != EXPECTED_FEATURE_COUNT:
        raise TestEvaluationError(
            f"Expected {EXPECTED_FEATURE_COUNT} metadata features, "
            f"found {len(feature_columns)}."
        )

    data = pd.read_csv(PROCESSED_DATA, index_col="source_row_position")
    assignments = pd.read_csv(ASSIGNMENTS)
    if data.index.has_duplicates:
        raise TestEvaluationError("source_row_position is not unique.")
    if assignments["row_position"].duplicated().any():
        raise TestEvaluationError("Split assignments contain duplicate row positions.")
    if set(assignments["row_position"]) != set(data.index):
        raise TestEvaluationError(
            "Split assignments do not match the cleaned data row positions."
        )
    expected_data_columns = [*feature_columns, CLASS_COLUMN]
    if list(data.columns) != expected_data_columns:
        raise TestEvaluationError(
            "Cleaned-data columns do not match metadata features plus Class. "
            f"Found {list(data.columns)!r}."
        )

    train_positions = assignments.loc[
        assignments["partition"].eq("train"),
        "row_position",
    ].astype(np.int64)
    test_positions = assignments.loc[
        assignments["partition"].eq("test"),
        "row_position",
    ].astype(np.int64)
    if len(train_positions) != EXPECTED_TRAIN_ROWS:
        raise TestEvaluationError(
            f"Expected {EXPECTED_TRAIN_ROWS:,} training rows, "
            f"found {len(train_positions):,}."
        )
    if len(test_positions) != EXPECTED_TEST_ROWS:
        raise TestEvaluationError(
            f"Expected {EXPECTED_TEST_ROWS:,} test rows, "
            f"found {len(test_positions):,}."
        )
    if train_positions.duplicated().any() or test_positions.duplicated().any():
        raise TestEvaluationError("Training or test row positions are not unique.")
    if set(train_positions).intersection(set(test_positions)):
        raise TestEvaluationError("Training and test row positions overlap.")

    test_data = data.loc[test_positions]
    X_test = test_data.loc[:, feature_columns].reset_index(drop=True)
    y_test = test_data[CLASS_COLUMN].reset_index(drop=True)
    if CLASS_COLUMN in X_test.columns or "source_row_position" in X_test.columns:
        raise TestEvaluationError("Target or row-position metadata entered X_test.")
    if X_test.isna().any().any():
        raise TestEvaluationError("Test model inputs contain missing values.")
    if not all(
        pd.api.types.is_numeric_dtype(X_test[column])
        for column in feature_columns
    ):
        raise TestEvaluationError("All test model inputs must be numeric.")
    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise TestEvaluationError("Test model inputs contain infinite values.")
    if y_test.isna().any():
        raise TestEvaluationError("Test target contains missing labels.")

    pipeline = joblib.load(MODEL_PATH)
    if not hasattr(pipeline, "feature_names_in_"):
        raise TestEvaluationError("Pipeline does not record feature_names_in_.")
    if list(pipeline.feature_names_in_) != feature_columns:
        raise TestEvaluationError(
            "Pipeline feature order does not match model metadata."
        )
    classifier = pipeline.named_steps.get("classifier")
    if not isinstance(classifier, SVC):
        raise TestEvaluationError("Selected pipeline does not contain an SVC.")
    expected_params = {
        "C": 10.0,
        "kernel": "rbf",
        "gamma": "scale",
        "class_weight": None,
    }
    if any(
        classifier.get_params()[key] != value
        for key, value in expected_params.items()
    ):
        raise TestEvaluationError("Selected SVC parameters do not match metadata.")
    probability_setting = classifier.get_params()["probability"]
    if probability_setting not in (False, "deprecated"):
        raise TestEvaluationError("Selected SVC unexpectedly enables probability.")
    if hasattr(classifier, "predict_proba"):
        raise TestEvaluationError("Selected SVC unexpectedly exposes predict_proba.")

    class_order = list(classifier.classes_)
    if len(class_order) != 7 or not set(y_test).issubset(set(class_order)):
        raise TestEvaluationError("Test labels do not match the seven model classes.")
    if model_metadata.get("class_labels") != class_order:
        raise TestEvaluationError(
            "Model metadata class order does not match classifier.classes_."
        )
    if sha256_file(MODEL_PATH) != model_hash:
        raise TestEvaluationError("Pipeline changed while it was loaded.")

    cleaning_metadata = (
        PROJECT_ROOT / "data" / "processed" / "dry_bean_clean_metadata.json"
    )
    processed_hash = sha256_file(PROCESSED_DATA)
    if cleaning_metadata.exists():
        cleaning = read_json(cleaning_metadata)
        if cleaning.get("processed_sha256") != processed_hash:
            raise TestEvaluationError(
                "Cleaned data hash does not match cleaning metadata."
            )
    return {
        "pipeline": pipeline,
        "classifier": classifier,
        "model_hash": model_hash,
        "model_metadata": model_metadata,
        "feature_columns": feature_columns,
        "class_order": class_order,
        "X_test": X_test,
        "y_test": y_test,
        "test_positions": test_positions.reset_index(drop=True),
        "processed_hash": processed_hash,
        "assignments_hash": sha256_file(ASSIGNMENTS),
        "cleaning_metadata_hash": (
            sha256_file(cleaning_metadata) if cleaning_metadata.exists() else None
        ),
    }


def check_existing_results(
    predictions: pd.DataFrame,
    validated: dict[str, object],
) -> bool:
    """Refuse to combine results from different inputs; report exact reuse."""
    metadata_path = RESULTS_DIR / "test_evaluation_metadata.json"
    predictions_path = RESULTS_DIR / "test_predictions.csv"
    if not predictions_path.exists() and not metadata_path.exists():
        return False
    if not predictions_path.exists() or not metadata_path.exists():
        raise TestEvaluationError(
            "Existing test outputs are incomplete. Remove or resolve them manually."
        )

    previous_metadata = read_json(metadata_path)
    comparisons = {
        "model_sha256": validated["model_hash"],
        "processed_data_sha256": validated["processed_hash"],
        "split_assignments_sha256": validated["assignments_hash"],
    }
    for key, expected_value in comparisons.items():
        if previous_metadata.get(key) != expected_value:
            raise TestEvaluationError(
                f"Existing test result has a different {key}; refusing to merge."
            )
    if previous_metadata.get("feature_columns") != validated["feature_columns"]:
        raise TestEvaluationError("Existing test result used different features.")
    if previous_metadata.get("class_order") != validated["class_order"]:
        raise TestEvaluationError("Existing test result used a different class order.")

    previous_predictions = pd.read_csv(predictions_path)
    try:
        pd.testing.assert_frame_equal(
            previous_predictions,
            predictions,
            check_dtype=False,
        )
    except AssertionError as exc:
        raise TestEvaluationError(
            "Existing test predictions differ from the frozen model result."
        ) from exc
    return True


def save_confusion_plot(
    matrix: pd.DataFrame,
    path: Path,
    normalized: bool,
) -> None:
    """Save a readable confusion-matrix heatmap with explicit axes."""
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    image = ax.imshow(
        matrix.to_numpy(),
        cmap="Blues",
        vmin=0,
        vmax=1 if normalized else None,
    )
    labels = matrix.index.tolist()
    ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.set_xlabel("Predicted class (columns)")
    ax.set_ylabel("True class (rows)")
    ax.set_title(
        "Test confusion matrix (row-normalized)"
        if normalized
        else "Test confusion matrix (counts)"
    )
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix.iat[row, column]
            text = f"{value:.2f}" if normalized else f"{int(value)}"
            ax.text(
                column,
                row,
                text,
                ha="center",
                va="center",
                color="white" if value > (0.5 if normalized else matrix.to_numpy().max() / 2) else "black",
                fontsize=9,
            )
    fig.colorbar(
        image,
        ax=ax,
        label="Row proportion" if normalized else "Count",
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_class_metric_plot(
    class_table: pd.DataFrame,
    path: Path,
) -> None:
    """Plot class precision, recall, and F1 on a zero-to-one axis."""
    positions = np.arange(len(class_table))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    for offset, metric, color in (
        (-width, "precision", "#4C78A8"),
        (0, "recall", "#F58518"),
        (width, "f1", "#54A24B"),
    ):
        ax.bar(
            positions + offset,
            class_table[metric],
            width=width,
            label=metric.capitalize(),
            color=color,
        )
    ax.set_xticks(positions, class_table.index.tolist())
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_xlabel("Class")
    ax.set_title("Test class metrics in fixed model class order")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def append_evaluation_status(
    metadata_path: Path,
    model_hash: str,
) -> None:
    """Persist completed test status without touching the pipeline."""
    selected_metadata = read_json(MODEL_METADATA)
    selected_metadata.update(
        {
            "test_evaluated": True,
            "test_evaluation_metadata": str(metadata_path.resolve()),
            "test_evaluation_model_sha256": model_hash,
            "note": (
                "The selected pipeline was fitted on all training rows. "
                "Its separate final test evaluation is recorded in "
                "test_evaluation_metadata.json."
            ),
        }
    )
    write_json(MODEL_METADATA, selected_metadata)

    settings = pd.read_csv(MODELING_SETTINGS)
    settings_map = dict(zip(settings["setting"], settings["value"]))
    settings_map.update(
        {
            "test_evaluated": True,
            "test_evaluation_status": "completed",
            "test_evaluation_metadata": str(metadata_path.resolve()),
        }
    )
    pd.DataFrame(
        [
            {"setting": key, "value": value}
            for key, value in settings_map.items()
        ]
    ).to_csv(MODELING_SETTINGS, index=False)


def run() -> dict[str, object]:
    """Evaluate the frozen pipeline on the held-out test partition."""
    validated = validate_inputs()
    X_test = validated["X_test"]
    y_test = validated["y_test"]
    class_order = validated["class_order"]
    pipeline = validated["pipeline"]

    predictions = pipeline.predict(X_test)
    predictions = pd.Series(predictions, index=y_test.index, name="predicted_class")
    if not set(predictions).issubset(set(class_order)):
        raise TestEvaluationError("Prediction labels are outside model.classes_.")

    prediction_table = pd.DataFrame(
        {
            "source_row_position": validated["test_positions"],
            "true_class": y_test,
            "predicted_class": predictions,
            "correct": y_test.eq(predictions),
        }
    )
    previous_results_matched = check_existing_results(prediction_table, validated)

    labels = class_order
    matrix_values = confusion_matrix(y_test, predictions, labels=labels)
    matrix = pd.DataFrame(
        matrix_values,
        index=pd.Index(labels, name="true_class"),
        columns=pd.Index(labels, name="predicted_class"),
    )
    normalized_values = np.divide(
        matrix_values,
        matrix_values.sum(axis=1, keepdims=True),
        out=np.zeros_like(matrix_values, dtype=float),
        where=matrix_values.sum(axis=1, keepdims=True) != 0,
    )
    normalized = pd.DataFrame(
        normalized_values,
        index=matrix.index,
        columns=matrix.columns,
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=labels,
        zero_division=0,
    )
    correct_by_class = np.diag(matrix_values)
    class_table = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
            "correct": correct_by_class.astype(int),
        },
        index=pd.Index(labels, name="class"),
    )
    class_table["incorrect"] = class_table["support"] - class_table["correct"]

    accuracy = float(accuracy_score(y_test, predictions))
    macro_precision = float(
        precision_score(y_test, predictions, average="macro", zero_division=0)
    )
    macro_recall = float(
        recall_score(y_test, predictions, average="macro", zero_division=0)
    )
    macro_f1 = float(
        f1_score(y_test, predictions, average="macro", zero_division=0)
    )
    correct_total = int(prediction_table["correct"].sum())
    test_metrics = pd.DataFrame(
        [
            {"metric": "macro_f1", "value": macro_f1},
            {"metric": "accuracy", "value": accuracy},
            {"metric": "macro_precision", "value": macro_precision},
            {"metric": "macro_recall", "value": macro_recall},
            {"metric": "correct_predictions", "value": correct_total},
            {
                "metric": "incorrect_predictions",
                "value": len(prediction_table) - correct_total,
            },
            {"metric": "test_rows", "value": len(prediction_table)},
        ]
    )

    report_dict = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    report_table = pd.DataFrame(report_dict).T
    report_table.index.name = "class_or_average"

    pair_rows = []
    support_by_class = class_table["support"].to_dict()
    for (true_class, predicted_class), count in (
        prediction_table.loc[~prediction_table["correct"]]
        .groupby(["true_class", "predicted_class"])
        .size()
        .sort_values(ascending=False)
        .items()
    ):
        pair_rows.append(
            {
                "true_class": true_class,
                "predicted_class": predicted_class,
                "count": int(count),
                "true_support": int(support_by_class[true_class]),
                "proportion_of_true_class": count / support_by_class[true_class],
            }
        )
    confusion_pairs = pd.DataFrame(
        pair_rows,
        columns=[
            "true_class",
            "predicted_class",
            "count",
            "true_support",
            "proportion_of_true_class",
        ],
    )

    tuned = pd.read_csv(TUNED_SUMMARY)
    selected_row = tuned.loc[tuned["model"].eq("rbf_svc_tuned")].iloc[0]
    cv_test_comparison = pd.DataFrame(
        [
            {
                "metric": "macro_f1",
                "cv_mean": selected_row["f1_macro_mean"],
                "cv_std_ddof0": selected_row["f1_macro_std"],
                "test_value": macro_f1,
            },
            {
                "metric": "accuracy",
                "cv_mean": selected_row["accuracy_mean"],
                "cv_std_ddof0": selected_row["accuracy_std"],
                "test_value": accuracy,
            },
            {
                "metric": "macro_precision",
                "cv_mean": selected_row["precision_macro_mean"],
                "cv_std_ddof0": selected_row["precision_macro_std"],
                "test_value": macro_precision,
            },
            {
                "metric": "macro_recall",
                "cv_mean": selected_row["recall_macro_mean"],
                "cv_std_ddof0": selected_row["recall_macro_std"],
                "test_value": macro_recall,
            },
        ]
    )

    if len(prediction_table) != EXPECTED_TEST_ROWS:
        raise TestEvaluationError("Prediction row count is incorrect.")
    if int(matrix_values.sum()) != EXPECTED_TEST_ROWS:
        raise TestEvaluationError("Confusion-matrix total is incorrect.")
    if int(np.trace(matrix_values)) != correct_total:
        raise TestEvaluationError("Confusion-matrix diagonal is incorrect.")
    if int(support.sum()) != EXPECTED_TEST_ROWS:
        raise TestEvaluationError("Class support total is incorrect.")
    if not np.allclose(normalized.sum(axis=1), 1.0):
        raise TestEvaluationError("Normalized confusion-matrix rows do not sum to 1.")
    if not set(predictions).issubset(set(class_order)):
        raise TestEvaluationError("Predictions contain unknown labels.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prediction_table.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
    test_metrics.to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
    class_table.reset_index().to_csv(
        RESULTS_DIR / "test_classification_report.csv",
        index=False,
    )
    matrix.to_csv(RESULTS_DIR / "test_confusion_matrix.csv")
    normalized.to_csv(RESULTS_DIR / "test_confusion_matrix_normalized.csv")
    confusion_pairs.to_csv(
        RESULTS_DIR / "test_confusion_pairs.csv",
        index=False,
    )
    cv_test_comparison.to_csv(
        RESULTS_DIR / "cv_test_comparison.csv",
        index=False,
    )
    save_confusion_plot(
        matrix,
        RESULTS_DIR / "test_confusion_matrix.png",
        normalized=False,
    )
    save_confusion_plot(
        normalized,
        RESULTS_DIR / "test_confusion_matrix_normalized.png",
        normalized=True,
    )
    save_class_metric_plot(
        class_table,
        RESULTS_DIR / "test_class_metrics.png",
    )

    model_hash_after = sha256_file(MODEL_PATH)
    if model_hash_after != validated["model_hash"]:
        raise TestEvaluationError("Pipeline changed during test evaluation.")
    evaluation_time = datetime.now(ZoneInfo("Europe/Kiev")).isoformat()
    metadata = {
        "test_evaluated": True,
        "evaluation_time": evaluation_time,
        "model_sha256": validated["model_hash"],
        "processed_data_sha256": validated["processed_hash"],
        "split_assignments_sha256": validated["assignments_hash"],
        "cleaning_metadata_sha256": validated["cleaning_metadata_hash"],
        "feature_columns": validated["feature_columns"],
        "class_order": class_order,
        "training_rows": EXPECTED_TRAIN_ROWS,
        "test_rows": len(prediction_table),
        "model_retrained": False,
        "pipeline_fitted_during_evaluation": False,
        "prediction_method": "pipeline.predict",
        "probability_generated": False,
        "previous_matching_results_found": previous_results_matched,
        "test_outputs": {
            "predictions": "results/test_predictions.csv",
            "metrics": "results/test_metrics.csv",
            "classification_report": "results/test_classification_report.csv",
            "confusion_matrix": "results/test_confusion_matrix.csv",
            "normalized_confusion_matrix": (
                "results/test_confusion_matrix_normalized.csv"
            ),
            "confusion_pairs": "results/test_confusion_pairs.csv",
            "cv_test_comparison": "results/cv_test_comparison.csv",
        },
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    metadata_path = RESULTS_DIR / "test_evaluation_metadata.json"
    write_json(metadata_path, metadata)
    append_evaluation_status(metadata_path, validated["model_hash"])

    if sha256_file(MODEL_PATH) != EXPECTED_MODEL_SHA256:
        raise TestEvaluationError("Pipeline hash changed after evaluation.")

    return {
        "prediction_table": prediction_table,
        "test_metrics": test_metrics,
        "class_table": class_table,
        "matrix": matrix,
        "normalized": normalized,
        "confusion_pairs": confusion_pairs,
        "cv_test_comparison": cv_test_comparison,
        "metadata": metadata,
        "previous_results_matched": previous_results_matched,
    }


def print_results(results: dict[str, object]) -> None:
    """Print the principal test results."""
    test_metrics = results["test_metrics"].set_index("metric")["value"]
    class_table = results["class_table"]
    confusion_pairs = results["confusion_pairs"]
    comparison = results["cv_test_comparison"]

    print("DRY BEAN FINAL TEST EVALUATION")
    print("Frozen pipeline was loaded and used with predict only.")
    print("Model retrained: False")
    print(f"Test rows: {int(test_metrics['test_rows']):,}")
    print(f"Macro F1: {test_metrics['macro_f1']:.9f}")
    print(f"Accuracy: {test_metrics['accuracy']:.9f}")
    print(f"Macro Precision: {test_metrics['macro_precision']:.9f}")
    print(f"Macro Recall: {test_metrics['macro_recall']:.9f}")
    print(
        f"Correct / incorrect: {int(test_metrics['correct_predictions']):,} / "
        f"{int(test_metrics['incorrect_predictions']):,}"
    )
    print("\nClass metrics:")
    print(class_table.to_string())
    print("\nTop directed confusions:")
    print(confusion_pairs.head(10).to_string(index=False))
    print("\nCV and test comparison:")
    print(comparison.to_string(index=False))
    print(
        "\nPrevious matching test results found: "
        f"{results['previous_results_matched']}"
    )
    print(f"Pipeline SHA-256 unchanged: {EXPECTED_MODEL_SHA256}")


def main() -> int:
    """Run final test evaluation and return a process exit status."""
    try:
        results = run()
        print_results(results)
    except (TestEvaluationError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
