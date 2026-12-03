#!/usr/bin/env python3
"""Compare fixed, pre-specified model configurations on the held-out test set."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from zoneinfo import ZoneInfo

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

import evaluate_test
import train_models


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "final_comparison"
MODELS_DIR = RESULTS_DIR / "models"
MODEL_CONFIGURATIONS = RESULTS_DIR / "model_configurations.json"
COMPARISON_METADATA = RESULTS_DIR / "comparison_metadata.json"
SELECTED_MODEL = "F_rbf_svm_tuned_selected"
EXPECTED_SELECTED_HASH = (
    "9a1aec37ad3d569351f758dff451248405765de1f50197fa77b38274d5e6b4b6"
)
CONFIGURATION_IDS = (
    "A_dummy_baseline",
    "B_logreg_baseline_scaled",
    "C_rbf_svm_baseline_scaled",
    "D_random_forest_baseline_unscaled",
    "E_logreg_tuned_scaled",
    SELECTED_MODEL,
)


class ComparisonError(Exception):
    """An expected validation or comparison error."""


def sha256_file(path: Path) -> str:
    """Return a SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, object]:
    """Read a JSON object."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ComparisonError(f"Could not read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ComparisonError(f"Expected a JSON object in {path}.")
    return value


def write_json(path: Path, value: dict[str, object]) -> None:
    """Write deterministic JSON."""
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def json_parameters(estimator: object) -> dict[str, object]:
    """Return JSON-safe non-deep estimator parameters."""
    return {
        key: value
        for key, value in estimator.get_params(deep=False).items()
        if isinstance(value, (str, int, float, bool, type(None)))
    }


def pipeline_description(pipeline: object) -> list[dict[str, object]]:
    """Describe Pipeline steps and fitted classifier settings."""
    return [
        {
            "step": name,
            "estimator_type": type(estimator).__name__,
            "parameters": json_parameters(estimator),
        }
        for name, estimator in pipeline.steps
    ]


def validate_recorded_parameters() -> None:
    """Verify the tuned parameters stored by the prior search."""
    search_best = pd.read_csv(
        PROJECT_ROOT / "results" / "modeling_grid_search_best.csv"
    ).set_index("model")
    logistic_params = json.loads(
        search_best.loc["logistic_regression", "best_params"]
    )
    svm_params = json.loads(search_best.loc["rbf_svc", "best_params"])
    if logistic_params != {
        "classifier__C": 100,
        "classifier__class_weight": None,
    }:
        raise ComparisonError(
            f"Recorded tuned Logistic Regression parameters differ: "
            f"{logistic_params!r}"
        )
    if svm_params != {
        "classifier__C": 10,
        "classifier__class_weight": None,
        "classifier__gamma": "scale",
    }:
        raise ComparisonError(
            f"Recorded tuned SVM parameters differ: {svm_params!r}"
        )


def build_pipelines() -> dict[str, object]:
    """Build the fixed A-E pipelines from existing modeling definitions."""
    baselines = train_models.build_initial_models()
    tuned_logistic = clone(baselines["logistic_regression"])
    tuned_logistic.set_params(
        classifier__C=100,
        classifier__class_weight=None,
    )
    return {
        "A_dummy_baseline": baselines["dummy"],
        "B_logreg_baseline_scaled": baselines["logistic_regression"],
        "C_rbf_svm_baseline_scaled": baselines["rbf_svc"],
        "D_random_forest_baseline_unscaled": baselines["random_forest"],
        "E_logreg_tuned_scaled": tuned_logistic,
    }


def configuration_definitions(
    pipelines: dict[str, object],
    cv_sources: dict[str, str],
) -> dict[str, dict[str, object]]:
    """Return stable descriptions for all six configurations."""
    definitions = {}
    labels = {
        "A_dummy_baseline": "Dummy baseline",
        "B_logreg_baseline_scaled": "Logistic Regression baseline",
        "C_rbf_svm_baseline_scaled": "RBF-SVM baseline",
        "D_random_forest_baseline_unscaled": "Random Forest baseline",
        "E_logreg_tuned_scaled": "Logistic Regression tuned",
        SELECTED_MODEL: "RBF-SVM tuned selected",
    }
    algorithms = {
        "A_dummy_baseline": "DummyClassifier",
        "B_logreg_baseline_scaled": "LogisticRegression",
        "C_rbf_svm_baseline_scaled": "SVC",
        "D_random_forest_baseline_unscaled": "RandomForestClassifier",
        "E_logreg_tuned_scaled": "LogisticRegression",
        SELECTED_MODEL: "SVC",
    }
    stages = {
        "A_dummy_baseline": "baseline",
        "B_logreg_baseline_scaled": "baseline",
        "C_rbf_svm_baseline_scaled": "baseline",
        "D_random_forest_baseline_unscaled": "baseline",
        "E_logreg_tuned_scaled": "tuned",
        SELECTED_MODEL: "tuned",
    }
    scaling = {
        "A_dummy_baseline": False,
        "B_logreg_baseline_scaled": True,
        "C_rbf_svm_baseline_scaled": True,
        "D_random_forest_baseline_unscaled": False,
        "E_logreg_tuned_scaled": True,
        SELECTED_MODEL: True,
    }
    for configuration_id in CONFIGURATION_IDS:
        definitions[configuration_id] = {
            "model_id": configuration_id,
            "label": labels[configuration_id],
            "algorithm": algorithms[configuration_id],
            "stage": stages[configuration_id],
            "standard_scaler": scaling[configuration_id],
            "cv_source": cv_sources[configuration_id],
        }
        if configuration_id in pipelines:
            definitions[configuration_id]["pipeline"] = pipeline_description(
                pipelines[configuration_id]
            )
        else:
            definitions[configuration_id]["pipeline"] = (
                pipeline_description(joblib.load(EXPECTED_SELECTED_PATH))
            )
            definitions[configuration_id]["model_path"] = str(
                EXPECTED_SELECTED_PATH.resolve()
            )
            definitions[configuration_id]["model_sha256"] = (
                EXPECTED_SELECTED_HASH
            )
    return definitions


EXPECTED_SELECTED_PATH = (
    PROJECT_ROOT / "results" / "models" / "selected_pipeline.joblib"
)


def load_cv_sources() -> dict[str, dict[str, float]]:
    """Load stored CV means and ddof=0 standard deviations."""
    baseline = pd.read_csv(
        PROJECT_ROOT / "results" / "modeling_baseline_summary.csv"
    ).set_index("model")
    tuned = pd.read_csv(
        PROJECT_ROOT / "results" / "modeling_tuned_summary.csv"
    ).set_index("model")
    sources = {
        "A_dummy_baseline": ("baseline", "dummy"),
        "B_logreg_baseline_scaled": ("baseline", "logistic_regression"),
        "C_rbf_svm_baseline_scaled": ("baseline", "rbf_svc"),
        "D_random_forest_baseline_unscaled": ("baseline", "random_forest"),
        "E_logreg_tuned_scaled": (
            "tuned",
            "logistic_regression_tuned",
        ),
        SELECTED_MODEL: ("tuned", "rbf_svc_tuned"),
    }
    result = {}
    for configuration_id, (source, row_name) in sources.items():
        frame = baseline if source == "baseline" else tuned
        row = frame.loc[row_name]
        result[configuration_id] = {
            "cv_accuracy_mean": float(row["accuracy_mean"]),
            "cv_accuracy_std_ddof0": float(row["accuracy_std"]),
            "cv_precision_macro_mean": float(row["precision_macro_mean"]),
            "cv_precision_macro_std_ddof0": float(row["precision_macro_std"]),
            "cv_recall_macro_mean": float(row["recall_macro_mean"]),
            "cv_recall_macro_std_ddof0": float(row["recall_macro_std"]),
            "cv_f1_macro_mean": float(row["f1_macro_mean"]),
            "cv_f1_macro_std_ddof0": float(row["f1_macro_std"]),
        }
    return result


def signature_payload(
    definition: dict[str, object],
    training_hash: str,
    feature_columns: list[str],
    class_order: list[str],
    cache_context: dict[str, object] | None = None,
) -> str:
    """Create a stable cache signature for a fixed configuration."""
    payload = {
        "definition": definition,
        "training_data_sha256": training_hash,
        "feature_columns": feature_columns,
        "class_order": class_order,
    }
    if cache_context is not None:
        payload["cache_context"] = cache_context
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def load_previous_configurations() -> dict[str, dict[str, object]]:
    """Load prior configuration metadata if available."""
    if not MODEL_CONFIGURATIONS.exists():
        return {}
    payload = read_json(MODEL_CONFIGURATIONS)
    configurations = payload.get("configurations", [])
    if not isinstance(configurations, list):
        return {}
    return {
        item["model_id"]: item
        for item in configurations
        if isinstance(item, dict) and "model_id" in item
    }


def prepare_models(
    training_data: train_models.ModelingData,
    class_order: list[str],
    definitions: dict[str, dict[str, object]],
    training_hash: str,
    cache_context: dict[str, object],
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    """Fit missing A-E models on training rows and reuse compatible artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    built = build_pipelines()
    previous = load_previous_configurations()
    previous_comparison = (
        read_json(COMPARISON_METADATA) if COMPARISON_METADATA.exists() else {}
    )
    models = {}
    runtime = {}

    for configuration_id in CONFIGURATION_IDS[:-1]:
        definition = definitions[configuration_id]
        signature = signature_payload(
            definition,
            training_hash,
            list(training_data.X.columns),
            class_order,
            cache_context,
        )
        artifact = MODELS_DIR / f"{configuration_id}.joblib"
        prior = previous.get(configuration_id, {})
        # Upgrade legacy signatures only when the original run independently
        # recorded exactly the same data, split, versions and artifact hash.
        legacy_signature = signature_payload(
            definition, training_hash, list(training_data.X.columns), class_order
        )
        legacy_verified = (
            prior.get("configuration_signature") == legacy_signature
            and previous_comparison.get("processed_data_sha256") == training_hash
            and previous_comparison.get("split_assignments_sha256")
            == cache_context["split_assignments_sha256"]
            and previous_comparison.get("versions") == cache_context["versions"]
        )
        reusable = (
            artifact.exists()
            and (prior.get("configuration_signature") == signature or legacy_verified)
            and prior.get("model_artifact_sha256") == sha256_file(artifact)
        )
        if artifact.exists() and not reusable:
            raise ComparisonError(
                f"{configuration_id}: existing model cache does not match the "
                "data, split, versions or configuration. No model was overwritten. "
                "Use a separate output directory for a new experiment."
            )

        if reusable:
            pipeline = joblib.load(artifact)
            fit_time = prior.get("fit_time_seconds")
            fit_status = "reused_existing_training_fit"
            fitted_this_run = False
        else:
            pipeline = built[configuration_id]
            fit_start = time.perf_counter()
            pipeline.fit(training_data.X, training_data.y)
            fit_time = time.perf_counter() - fit_start
            fit_status = "fitted_on_training_rows_this_run"
            fitted_this_run = True
            joblib.dump(pipeline, artifact)

        if list(pipeline.classes_) != class_order:
            raise ComparisonError(
                f"{configuration_id} class order differs from selected model."
            )
        if list(pipeline.feature_names_in_) != list(training_data.X.columns):
            raise ComparisonError(
                f"{configuration_id} feature order differs from training input."
            )
        models[configuration_id] = pipeline
        runtime[configuration_id] = {
            **definition,
            "configuration_signature": signature,
            "cache_context": cache_context,
            "model_path": str(artifact.resolve()),
            "model_artifact_sha256": sha256_file(artifact),
            "fit_status": fit_status,
            "model_fitted_this_run": fitted_this_run,
            "fit_time_seconds": fit_time,
            "fit_time_source": (
                "measured_this_run"
                if fitted_this_run
                else "stored_prior_training_fit"
            ),
        }

    selected = joblib.load(EXPECTED_SELECTED_PATH)
    selected_hash = sha256_file(EXPECTED_SELECTED_PATH)
    if selected_hash != EXPECTED_SELECTED_HASH:
        raise ComparisonError("Selected pipeline hash changed.")
    if list(selected.classes_) != class_order:
        raise ComparisonError("Selected pipeline class order is unexpected.")
    models[SELECTED_MODEL] = selected
    prior_selected = previous.get(SELECTED_MODEL, {})
    runtime[SELECTED_MODEL] = {
        **definitions[SELECTED_MODEL],
        "configuration_signature": signature_payload(
            definitions[SELECTED_MODEL],
            training_hash,
            list(training_data.X.columns),
            class_order,
            cache_context,
        ),
        "cache_context": cache_context,
        "model_path": str(EXPECTED_SELECTED_PATH.resolve()),
        "model_artifact_sha256": selected_hash,
        "fit_status": "reused_frozen_selected_pipeline",
        "model_fitted_this_run": False,
        "fit_time_seconds": None,
        "fit_time_source": "not_measured_for_reused_selected_pipeline",
    }
    return models, runtime


def load_selected_predictions(
    test_positions: pd.Series,
    y_test: pd.Series,
) -> pd.Series:
    """Load and validate the existing frozen selected-SVM test predictions."""
    predictions_path = PROJECT_ROOT / "results" / "test_predictions.csv"
    metadata_path = PROJECT_ROOT / "results" / "test_evaluation_metadata.json"
    if not predictions_path.exists() or not metadata_path.exists():
        raise ComparisonError(
            "Existing selected-SVM test predictions are required for reuse."
        )
    metadata = read_json(metadata_path)
    if metadata.get("model_sha256") != EXPECTED_SELECTED_HASH:
        raise ComparisonError("Existing test results used a different model hash.")
    if metadata.get("processed_data_sha256") != sha256_file(
        evaluate_test.PROCESSED_DATA
    ):
        raise ComparisonError("Existing test results used different cleaned data.")
    if metadata.get("split_assignments_sha256") != sha256_file(
        evaluate_test.ASSIGNMENTS
    ):
        raise ComparisonError("Existing test results used a different split.")

    predictions = pd.read_csv(predictions_path)
    if list(predictions.columns) != [
        "source_row_position",
        "true_class",
        "predicted_class",
        "correct",
    ]:
        raise ComparisonError("Existing prediction table has unexpected columns.")
    if not predictions["source_row_position"].equals(
        pd.Series(test_positions.to_numpy())
    ):
        raise ComparisonError("Existing prediction row order differs.")
    if not predictions["true_class"].equals(pd.Series(y_test.to_numpy())):
        raise ComparisonError("Existing prediction true labels differ.")
    expected_correct = predictions["true_class"].eq(
        predictions["predicted_class"]
    )
    if not predictions["correct"].astype(bool).equals(expected_correct):
        raise ComparisonError("Existing correctness flags are inconsistent.")
    return predictions["predicted_class"]


def evaluate_configuration(
    configuration_id: str,
    definition: dict[str, object],
    predictions: pd.Series,
    y_test: pd.Series,
    class_order: list[str],
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate overall, class, and confusion results for one configuration."""
    labels = class_order
    matrix_values = confusion_matrix(y_test, predictions, labels=labels)
    matrix = pd.DataFrame(
        matrix_values,
        index=pd.Index(labels, name="true_class"),
        columns=pd.Index(labels, name="predicted_class"),
    )
    row_sums = matrix_values.sum(axis=1, keepdims=True)
    normalized_values = np.divide(
        matrix_values,
        row_sums,
        out=np.zeros_like(matrix_values, dtype=float),
        where=row_sums != 0,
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
    class_metrics = pd.DataFrame(
        {
            "model_id": configuration_id,
            "label": definition["label"],
            "class": labels,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
            "correct": correct_by_class.astype(int),
        }
    )
    class_metrics["incorrect"] = (
        class_metrics["support"] - class_metrics["correct"]
    )
    overall = {
        "model_id": configuration_id,
        "label": definition["label"],
        "algorithm": definition["algorithm"],
        "stage": definition["stage"],
        "standard_scaler": definition["standard_scaler"],
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "test_precision_macro": float(
            precision_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "test_recall_macro": float(
            recall_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "test_f1_macro": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "correct_predictions": int(np.trace(matrix_values)),
        "incorrect_predictions": int(len(predictions) - np.trace(matrix_values)),
    }
    if len(predictions) != evaluate_test.EXPECTED_TEST_ROWS:
        raise ComparisonError(f"{configuration_id} prediction count is incorrect.")
    if int(matrix_values.sum()) != evaluate_test.EXPECTED_TEST_ROWS:
        raise ComparisonError(f"{configuration_id} confusion total is incorrect.")
    if int(support.sum()) != evaluate_test.EXPECTED_TEST_ROWS:
        raise ComparisonError(f"{configuration_id} support total is incorrect.")
    if int(np.trace(matrix_values)) != int(y_test.eq(predictions).sum()):
        raise ComparisonError(f"{configuration_id} diagonal total is incorrect.")
    if not np.allclose(normalized.sum(axis=1), 1.0):
        raise ComparisonError(f"{configuration_id} normalized rows are invalid.")
    if not set(predictions).issubset(set(labels)):
        raise ComparisonError(f"{configuration_id} produced unknown labels.")
    return overall, class_metrics, matrix, normalized


def save_confusion_outputs(
    configuration_id: str,
    matrix: pd.DataFrame,
    normalized: pd.DataFrame,
) -> None:
    """Save count and row-normalized confusion outputs for one model."""
    output_dir = PROJECT_ROOT / "results" / "final_comparison"
    matrix.to_csv(
        output_dir / f"{configuration_id}_confusion_matrix.csv"
    )
    normalized.to_csv(
        output_dir / f"{configuration_id}_confusion_matrix_normalized.csv"
    )
    evaluate_test.save_confusion_plot(
        matrix,
        output_dir / f"{configuration_id}_confusion_matrix.png",
        normalized=False,
    )
    evaluate_test.save_confusion_plot(
        normalized,
        output_dir / f"{configuration_id}_confusion_matrix_normalized.png",
        normalized=True,
    )


def save_comparison_plots(
    main_table: pd.DataFrame,
    class_metrics: pd.DataFrame,
) -> None:
    """Save Macro F1 bars without test error bars and a model-class F1 heatmap."""
    plot_data = main_table.set_index("label")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(
        np.arange(len(plot_data)),
        plot_data["test_f1_macro"],
        color="#4C78A8",
    )
    ax.set_xticks(
        np.arange(len(plot_data)),
        plot_data.index,
        rotation=35,
        ha="right",
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test Macro F1")
    ax.set_title("Fixed configurations: held-out test Macro F1")
    for index, value in enumerate(plot_data["test_f1_macro"]):
        ax.text(index, value + 0.015, f"{value:.6f}", ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        PROJECT_ROOT
        / "results"
        / "final_comparison"
        / "test_macro_f1_comparison.png",
        bbox_inches="tight",
    )
    plt.close(fig)

    heatmap_data = (
        class_metrics.pivot(index="label", columns="class", values="f1")
        .reindex(main_table["label"])
    )
    fig, ax = plt.subplots(figsize=(12, 6.5))
    image = ax.imshow(
        heatmap_data.to_numpy(),
        cmap="Blues",
        vmin=0,
        vmax=1,
    )
    ax.set_xticks(
        np.arange(heatmap_data.shape[1]),
        heatmap_data.columns,
        rotation=35,
        ha="right",
    )
    ax.set_yticks(
        np.arange(heatmap_data.shape[0]),
        heatmap_data.index,
    )
    ax.set_xlabel("Class")
    ax.set_ylabel("Configuration")
    ax.set_title("Test class F1 by fixed configuration")
    for row in range(heatmap_data.shape[0]):
        for column in range(heatmap_data.shape[1]):
            value = heatmap_data.iat[row, column]
            ax.text(
                column,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > 0.6 else "black",
            )
    fig.colorbar(image, ax=ax, label="F1")
    fig.tight_layout()
    fig.savefig(
        PROJECT_ROOT
        / "results"
        / "final_comparison"
        / "class_f1_heatmap.png",
        bbox_inches="tight",
    )
    plt.close(fig)


def run_comparison() -> dict[str, object]:
    """Fit missing fixed models and compare all six on the same test rows."""
    validate_recorded_parameters()
    test_context = evaluate_test.validate_inputs()
    training_data = train_models.load_training_data(
        processed_path=evaluate_test.PROCESSED_DATA,
        assignments_path=evaluate_test.ASSIGNMENTS,
    )
    class_order = list(test_context["class_order"])
    feature_columns = list(test_context["feature_columns"])
    if list(training_data.X.columns) != feature_columns:
        raise ComparisonError("Training and test feature order differ.")
    if not set(training_data.y).issubset(set(class_order)):
        raise ComparisonError("Training labels contain unknown classes.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    Models_dir = MODELS_DIR
    Models_dir.mkdir(parents=True, exist_ok=True)
    pipeline_build = build_pipelines()
    cv_sources = {
        configuration_id: "stored_training_cv_summary"
        for configuration_id in CONFIGURATION_IDS
    }
    definitions = configuration_definitions(pipeline_build, cv_sources)
    training_hash = sha256_file(evaluate_test.PROCESSED_DATA)
    cache_context = {
        "signature_version": 2,
        "split_assignments_sha256": sha256_file(evaluate_test.ASSIGNMENTS),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    models, runtime_configurations = prepare_models(
        training_data,
        class_order,
        definitions,
        training_hash,
        cache_context,
    )

    X_test = test_context["X_test"]
    y_test = test_context["y_test"]
    test_positions = test_context["test_positions"]
    prediction_tables = []
    overall_rows = []
    class_tables = []
    matrices = {}

    for configuration_id in CONFIGURATION_IDS:
        definition = definitions[configuration_id]
        runtime = runtime_configurations[configuration_id]
        if configuration_id == SELECTED_MODEL:
            predictions = load_selected_predictions(test_positions, y_test)
            predict_time = None
            prediction_status = "reused_existing_frozen_pipeline_predictions"
        else:
            predict_start = time.perf_counter()
            predictions = pd.Series(
                models[configuration_id].predict(X_test),
                index=y_test.index,
                name="predicted_class",
            )
            predict_time = time.perf_counter() - predict_start
            prediction_status = "predicted_during_this_comparison"

        overall, class_metrics, matrix, normalized = evaluate_configuration(
            configuration_id,
            definition,
            predictions,
            y_test,
            class_order,
        )
        prediction_table = pd.DataFrame(
            {
                "model_id": configuration_id,
                "configuration": definition["label"],
                "source_row_position": test_positions,
                "true_class": y_test,
                "predicted_class": predictions,
                "correct": y_test.eq(predictions),
            }
        )
        prediction_tables.append(prediction_table)
        overall["fit_time_seconds"] = runtime["fit_time_seconds"]
        overall["fit_time_source"] = runtime["fit_time_source"]
        overall["predict_time_seconds"] = predict_time
        overall["fit_status"] = runtime["fit_status"]
        overall["prediction_status"] = prediction_status
        overall_rows.append(overall)
        class_tables.append(class_metrics)
        matrices[configuration_id] = matrix
        save_confusion_outputs(configuration_id, matrix, normalized)

    main_table = pd.DataFrame(overall_rows)
    class_metrics_table = pd.concat(class_tables, ignore_index=True)
    prediction_table = pd.concat(prediction_tables, ignore_index=True)
    cv_sources_values = load_cv_sources()
    cv_rows = []
    for row in main_table.itertuples(index=False):
        cv = cv_sources_values[row.model_id]
        cv_rows.append(
            {
                **row._asdict(),
                **cv,
                "test_minus_cv_f1_macro": (
                    row.test_f1_macro - cv["cv_f1_macro_mean"]
                ),
                "test_minus_cv_accuracy": (
                    row.test_accuracy - cv["cv_accuracy_mean"]
                ),
            }
        )
    cv_test_comparison = pd.DataFrame(cv_rows)

    tuning_rows = []
    for family, baseline_id, tuned_id in (
        (
            "Logistic Regression",
            "B_logreg_baseline_scaled",
            "E_logreg_tuned_scaled",
        ),
        (
            "RBF-SVM",
            "C_rbf_svm_baseline_scaled",
            SELECTED_MODEL,
        ),
    ):
        baseline = cv_test_comparison.set_index("model_id").loc[baseline_id]
        tuned = cv_test_comparison.set_index("model_id").loc[tuned_id]
        tuning_rows.append(
            {
                "model_family": family,
                "baseline_model_id": baseline_id,
                "tuned_model_id": tuned_id,
                "cv_macro_f1_baseline": baseline["cv_f1_macro_mean"],
                "cv_macro_f1_tuned": tuned["cv_f1_macro_mean"],
                "cv_macro_f1_delta": (
                    tuned["cv_f1_macro_mean"] - baseline["cv_f1_macro_mean"]
                ),
                "test_macro_f1_baseline": baseline["test_f1_macro"],
                "test_macro_f1_tuned": tuned["test_f1_macro"],
                "test_macro_f1_delta": (
                    tuned["test_f1_macro"] - baseline["test_f1_macro"]
                ),
                "test_accuracy_baseline": baseline["test_accuracy"],
                "test_accuracy_tuned": tuned["test_accuracy"],
                "test_accuracy_delta": (
                    tuned["test_accuracy"] - baseline["test_accuracy"]
                ),
            }
        )
    tuning_comparison = pd.DataFrame(tuning_rows)

    expected_selected = cv_test_comparison.set_index("model_id").loc[
        SELECTED_MODEL
    ]
    if not (
        abs(expected_selected["test_f1_macro"] - 0.9399407548106711) < 1e-12
        and abs(expected_selected["test_accuracy"] - 0.9269102990033222) < 1e-12
        and int(expected_selected["correct_predictions"]) == 2511
        and int(expected_selected["incorrect_predictions"]) == 198
    ):
        raise ComparisonError("Existing selected-SVM test results changed.")

    main_table.to_csv(
        RESULTS_DIR / "model_test_metrics.csv",
        index=False,
    )
    cv_test_comparison.to_csv(
        RESULTS_DIR / "cv_test_comparison.csv",
        index=False,
    )
    class_metrics_table.to_csv(
        RESULTS_DIR / "class_metrics.csv",
        index=False,
    )
    prediction_table.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False,
    )
    tuning_comparison.to_csv(
        RESULTS_DIR / "tuning_comparison.csv",
        index=False,
    )
    save_comparison_plots(cv_test_comparison, class_metrics_table)

    configurations_payload = {
        "configurations": [
            runtime_configurations[configuration_id]
            for configuration_id in CONFIGURATION_IDS
        ]
    }
    write_json(MODEL_CONFIGURATIONS, configurations_payload)

    processed_hash = sha256_file(evaluate_test.PROCESSED_DATA)
    split_hash = sha256_file(evaluate_test.ASSIGNMENTS)
    selected_hash = sha256_file(EXPECTED_SELECTED_PATH)
    if processed_hash != test_context["processed_hash"]:
        raise ComparisonError("Cleaned data changed during comparison.")
    if split_hash != test_context["assignments_hash"]:
        raise ComparisonError("Split assignments changed during comparison.")
    if selected_hash != EXPECTED_SELECTED_HASH:
        raise ComparisonError("Selected pipeline changed during comparison.")

    comparison_metadata = {
        "comparison_time": datetime.now(
            ZoneInfo("Europe/Kiev")
        ).isoformat(),
        "processed_data_sha256": processed_hash,
        "split_assignments_sha256": split_hash,
        "selected_model_sha256": selected_hash,
        "feature_columns": feature_columns,
        "class_order": class_order,
        "configuration_ids": list(CONFIGURATION_IDS),
        "configurations": [
            runtime_configurations[configuration_id]
            for configuration_id in CONFIGURATION_IDS
        ],
        "fitted_this_run": [
            configuration_id
            for configuration_id in CONFIGURATION_IDS
            if runtime_configurations[configuration_id]["model_fitted_this_run"]
        ],
        "reused_this_run": [
            configuration_id
            for configuration_id in CONFIGURATION_IDS
            if not runtime_configurations[configuration_id]["model_fitted_this_run"]
        ],
        "selected_pipeline_changed": False,
        "selected_svm_test_results_previously_exposed": True,
        "comparison_used_for_new_model_selection": False,
        "test_rows": evaluate_test.EXPECTED_TEST_ROWS,
        "training_rows": evaluate_test.EXPECTED_TRAIN_ROWS,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    write_json(COMPARISON_METADATA, comparison_metadata)

    return {
        "main_table": cv_test_comparison,
        "model_test_metrics": main_table,
        "class_metrics": class_metrics_table,
        "predictions": prediction_table,
        "tuning_comparison": tuning_comparison,
        "metadata": comparison_metadata,
    }


def load_existing_comparison() -> dict[str, object]:
    """Load and validate committed comparison outputs without fitting models."""
    required_paths = [
        MODEL_CONFIGURATIONS,
        COMPARISON_METADATA,
        RESULTS_DIR / "model_test_metrics.csv",
        RESULTS_DIR / "cv_test_comparison.csv",
        RESULTS_DIR / "class_metrics.csv",
        RESULTS_DIR / "test_predictions.csv",
        RESULTS_DIR / "tuning_comparison.csv",
        RESULTS_DIR / "test_macro_f1_comparison.png",
        RESULTS_DIR / "class_f1_heatmap.png",
    ]
    for configuration_id in CONFIGURATION_IDS:
        required_paths.extend(
            [
                RESULTS_DIR / f"{configuration_id}_confusion_matrix.csv",
                RESULTS_DIR
                / f"{configuration_id}_confusion_matrix_normalized.csv",
                RESULTS_DIR / f"{configuration_id}_confusion_matrix.png",
                RESULTS_DIR
                / f"{configuration_id}_confusion_matrix_normalized.png",
            ]
        )
    for path in required_paths:
        if not path.is_file():
            raise ComparisonError(f"Required comparison output not found: {path}")

    test_context = evaluate_test.validate_inputs()
    metadata = read_json(COMPARISON_METADATA)
    configurations = read_json(MODEL_CONFIGURATIONS)
    expected_hashes = {
        "processed_data_sha256": sha256_file(evaluate_test.PROCESSED_DATA),
        "split_assignments_sha256": sha256_file(evaluate_test.ASSIGNMENTS),
        "selected_model_sha256": EXPECTED_SELECTED_HASH,
    }
    for key, expected in expected_hashes.items():
        if metadata.get(key) != expected:
            raise ComparisonError(
                f"Stored comparison {key} does not match current inputs."
            )
    if metadata.get("feature_columns") != test_context["feature_columns"]:
        raise ComparisonError("Stored comparison feature order differs.")
    if metadata.get("class_order") != test_context["class_order"]:
        raise ComparisonError("Stored comparison class order differs.")
    if list(metadata.get("configuration_ids", [])) != list(CONFIGURATION_IDS):
        raise ComparisonError("Stored comparison configuration order differs.")
    configuration_items = configurations.get("configurations", [])
    if [
        item.get("model_id") for item in configuration_items
    ] != list(CONFIGURATION_IDS):
        raise ComparisonError("Stored model configurations are incomplete.")

    main_table = pd.read_csv(RESULTS_DIR / "cv_test_comparison.csv")
    model_test_metrics = pd.read_csv(RESULTS_DIR / "model_test_metrics.csv")
    class_metrics = pd.read_csv(RESULTS_DIR / "class_metrics.csv")
    predictions = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
    tuning_comparison = pd.read_csv(RESULTS_DIR / "tuning_comparison.csv")
    if list(main_table["model_id"]) != list(CONFIGURATION_IDS):
        raise ComparisonError("Main comparison table has unexpected models.")

    position_reference = None
    for configuration_id in CONFIGURATION_IDS:
        model_predictions = predictions.loc[
            predictions["model_id"].eq(configuration_id)
        ].reset_index(drop=True)
        model_classes = class_metrics.loc[
            class_metrics["model_id"].eq(configuration_id)
        ]
        matrix = pd.read_csv(
            RESULTS_DIR / f"{configuration_id}_confusion_matrix.csv",
            index_col=0,
        )
        normalized = pd.read_csv(
            RESULTS_DIR / f"{configuration_id}_confusion_matrix_normalized.csv",
            index_col=0,
        )
        if len(model_predictions) != evaluate_test.EXPECTED_TEST_ROWS:
            raise ComparisonError(
                f"{configuration_id} stored prediction count is incorrect."
            )
        if model_predictions["source_row_position"].nunique() != (
            evaluate_test.EXPECTED_TEST_ROWS
        ):
            raise ComparisonError(
                f"{configuration_id} stored row positions are not unique."
            )
        positions = model_predictions["source_row_position"].tolist()
        if position_reference is None:
            position_reference = positions
        elif positions != position_reference:
            raise ComparisonError(
                f"{configuration_id} does not use the same test row order."
            )
        if int(matrix.to_numpy().sum()) != evaluate_test.EXPECTED_TEST_ROWS:
            raise ComparisonError(
                f"{configuration_id} confusion total is incorrect."
            )
        if int(matrix.to_numpy().trace()) != int(
            model_predictions["correct"].sum()
        ):
            raise ComparisonError(
                f"{configuration_id} confusion diagonal is incorrect."
            )
        if int(model_classes["support"].sum()) != evaluate_test.EXPECTED_TEST_ROWS:
            raise ComparisonError(
                f"{configuration_id} class support total is incorrect."
            )
        if not np.allclose(normalized.sum(axis=1), 1.0):
            raise ComparisonError(
                f"{configuration_id} normalized confusion rows are invalid."
            )
        if not set(model_predictions["predicted_class"]).issubset(
            set(test_context["class_order"])
        ):
            raise ComparisonError(
                f"{configuration_id} contains unknown predicted labels."
            )

    selected_rows = main_table.loc[
        main_table["model_id"].eq(SELECTED_MODEL)
    ].set_index("model_id")
    if len(selected_rows) != 1:
        raise ComparisonError("Selected SVM comparison row is missing.")
    selected = selected_rows.iloc[0]
    if not (
        abs(selected["test_f1_macro"] - 0.9399407548106711) < 1e-12
        and abs(selected["test_accuracy"] - 0.9269102990033222) < 1e-12
        and int(selected["correct_predictions"]) == 2511
        and int(selected["incorrect_predictions"]) == 198
    ):
        raise ComparisonError("Stored selected-SVM test metrics changed.")

    selected_comparison_predictions = predictions.loc[
        predictions["model_id"].eq(SELECTED_MODEL),
        ["source_row_position", "true_class", "predicted_class", "correct"],
    ].reset_index(drop=True)
    existing_test_predictions = pd.read_csv(
        PROJECT_ROOT / "results" / "test_predictions.csv"
    )
    try:
        pd.testing.assert_frame_equal(
            selected_comparison_predictions,
            existing_test_predictions,
            check_dtype=False,
        )
    except AssertionError as exc:
        raise ComparisonError(
            "Stored selected-SVM comparison predictions differ from test outputs."
        ) from exc

    return {
        "main_table": main_table,
        "model_test_metrics": model_test_metrics,
        "class_metrics": class_metrics,
        "predictions": predictions,
        "tuning_comparison": tuning_comparison,
        "metadata": metadata,
        "configuration_metadata": configurations,
        "source": "committed_results_validated_without_model_fitting",
    }


def print_results(results: dict[str, object]) -> None:
    """Print the fixed comparison table and tuning deltas."""
    print("DRY BEAN FIXED MODEL TEST COMPARISON")
    print("No GridSearchCV, model selection, or tuning was performed.")
    print(results["main_table"][[
        "model_id",
        "cv_f1_macro_mean",
        "test_f1_macro",
        "test_accuracy",
        "test_precision_macro",
        "test_recall_macro",
        "correct_predictions",
        "incorrect_predictions",
    ]].to_string(index=False))
    print("\nTuning comparison:")
    print(results["tuning_comparison"].to_string(index=False))
    print(
        "\nSelected pipeline unchanged: "
        f"{results['metadata']['selected_model_sha256']}"
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Load or regenerate the fixed model test comparison."
    )
    parser.add_argument(
        "--fit-missing",
        action="store_true",
        help=(
            "Fit any missing A-E models on training data and regenerate results. "
            "By default, committed comparison outputs are validated and reused."
        ),
    )
    return parser.parse_args()


def main() -> int:
    """Run comparison and return a process exit status."""
    args = parse_args()
    try:
        results = run_comparison() if args.fit_missing else load_existing_comparison()
        print_results(results)
    except (ComparisonError, evaluate_test.TestEvaluationError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
