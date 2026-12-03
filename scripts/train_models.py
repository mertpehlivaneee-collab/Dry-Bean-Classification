#!/usr/bin/env python3
"""Compare and tune Dry Bean classifiers using training data only."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CLASS_COLUMN = "Class"
FEATURE_COLUMNS = (
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
)
EXPECTED_TRAIN_ROWS = 10_834
EXPECTED_TEST_ROWS = 2_709
N_SPLITS = 5
RANDOM_STATE = 42
PRIMARY_METRIC = "f1_macro"
METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro")

DEFAULT_PROCESSED_DATA = Path("data/processed/dry_bean_clean.csv")
DEFAULT_ASSIGNMENTS = Path("results/split_assignments.csv")
DEFAULT_OUTPUT_DIR = Path("results")
DEFAULT_MODEL_PATH = Path("results/models/selected_pipeline.joblib")


class ModelingError(Exception):
    """An expected validation or modeling error."""


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ModelingData:
    """Validated training inputs and non-model metadata."""

    X: pd.DataFrame
    y: pd.Series
    source_row_positions: pd.Series
    validation: pd.DataFrame


def scoring_metrics() -> dict[str, object]:
    """Return the common scoring definition with zero_division=0."""
    return {
        "accuracy": make_scorer(accuracy_score),
        "precision_macro": make_scorer(
            precision_score,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": make_scorer(
            recall_score,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": make_scorer(
            f1_score,
            average="macro",
            zero_division=0,
        ),
    }


def load_training_data(
    processed_path: Path = DEFAULT_PROCESSED_DATA,
    assignments_path: Path = DEFAULT_ASSIGNMENTS,
) -> ModelingData:
    """Load and validate the fixed training partition without test features."""
    for path, description in (
        (processed_path, "Processed data"),
        (assignments_path, "Split assignments"),
    ):
        if not path.exists():
            raise ModelingError(f"{description} not found: {path}")
        if not path.is_file():
            raise ModelingError(f"{description} path is not a file: {path}")

    try:
        data = pd.read_csv(
            processed_path,
            index_col="source_row_position",
        )
        assignments = pd.read_csv(assignments_path)
    except (OSError, ValueError) as exc:
        raise ModelingError(f"Could not load modeling inputs: {exc}") from exc

    required_columns = [*FEATURE_COLUMNS, CLASS_COLUMN]
    if list(data.columns) != required_columns:
        raise ModelingError(
            "Processed data columns do not match the 16 original predictors "
            f"and Class. Found: {list(data.columns)!r}"
        )
    if list(assignments.columns) != [
        "row_position",
        "partition",
        "group_id",
        "source_sha256",
    ]:
        raise ModelingError(
            f"Unexpected split assignment columns: {list(assignments.columns)!r}"
        )
    if data.index.has_duplicates:
        raise ModelingError("source_row_position values are not unique.")
    if not set(assignments["row_position"]).issubset(set(data.index)):
        raise ModelingError("Split assignments contain unknown source positions.")
    if set(assignments["row_position"]) != set(data.index):
        raise ModelingError("Every cleaned source row must have one assignment.")
    if assignments["row_position"].duplicated().any():
        raise ModelingError("A source row appears more than once in assignments.")
    if not set(assignments["partition"]).issubset({"train", "test"}):
        raise ModelingError("Unknown partition label found.")
    if data[required_columns].isna().any().any():
        raise ModelingError("Modeling columns contain missing values.")
    if not all(
        pd.api.types.is_numeric_dtype(data[column])
        for column in FEATURE_COLUMNS
    ):
        raise ModelingError("All 16 model inputs must be numeric.")

    train_assignments = assignments.loc[
        assignments["partition"].eq("train"),
        ["row_position"],
    ]
    test_assignments = assignments.loc[
        assignments["partition"].eq("test"),
        ["row_position"],
    ]
    train_positions = train_assignments["row_position"].astype(np.int64)
    test_positions = test_assignments["row_position"].astype(np.int64)
    if len(train_positions) != EXPECTED_TRAIN_ROWS:
        raise ModelingError(
            f"Expected {EXPECTED_TRAIN_ROWS:,} training rows, "
            f"found {len(train_positions):,}."
        )
    if len(test_positions) != EXPECTED_TEST_ROWS:
        raise ModelingError(
            f"Expected {EXPECTED_TEST_ROWS:,} test rows, "
            f"found {len(test_positions):,}."
        )
    if train_positions.duplicated().any() or test_positions.duplicated().any():
        raise ModelingError("Training or test row positions are not unique.")
    overlap = set(train_positions).intersection(set(test_positions))
    if overlap:
        raise ModelingError(
            f"Training and test positions overlap: {len(overlap):,} rows."
        )

    train_data = data.loc[train_positions]
    X = train_data.loc[:, FEATURE_COLUMNS].reset_index(drop=True)
    y = train_data[CLASS_COLUMN].reset_index(drop=True)
    if list(X.columns) != list(FEATURE_COLUMNS) or X.shape != (
        EXPECTED_TRAIN_ROWS,
        len(FEATURE_COLUMNS),
    ):
        raise ModelingError("Unexpected model input shape or columns.")
    if CLASS_COLUMN in X.columns or "source_row_position" in X.columns:
        raise ModelingError("Class or row-position metadata entered the model inputs.")
    if y.isna().any() or y.nunique() != 7:
        raise ModelingError("Training target must contain seven complete classes.")

    validation = pd.DataFrame(
        [
            {"check": "training_rows", "value": len(X)},
            {"check": "test_rows", "value": len(test_positions)},
            {"check": "feature_count", "value": X.shape[1]},
            {"check": "unique_source_positions", "value": data.index.nunique()},
            {"check": "train_test_overlap", "value": len(overlap)},
            {"check": "class_count", "value": y.nunique()},
            {"check": "missing_model_inputs", "value": int(X.isna().sum().sum())},
            {
                "check": "class_in_inputs",
                "value": int(CLASS_COLUMN in X.columns),
            },
            {
                "check": "row_position_in_inputs",
                "value": int("source_row_position" in X.columns),
            },
        ]
    )
    return ModelingData(
        X=X,
        y=y,
        source_row_positions=train_positions.reset_index(drop=True),
        validation=validation,
    )


def make_cv_splits(y: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create the shared stratified folds used for every experiment."""
    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    return list(splitter.split(np.zeros(len(y)), y))


def build_initial_models() -> dict[str, Pipeline]:
    """Build the four requested baseline pipelines."""
    return {
        "dummy": Pipeline(
            [
                (
                    "classifier",
                    DummyClassifier(strategy="most_frequent"),
                )
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        l1_ratio=0.0,
                        max_iter=5_000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "rbf_svc": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    # SVC probability defaults to False in scikit-learn 1.9.
                    SVC(
                        kernel="rbf",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                )
            ]
        ),
    }


def build_scaling_pipelines() -> dict[tuple[str, str], Pipeline]:
    """Build scaled and unscaled versions with identical classifier parameters."""
    baselines = build_initial_models()
    pipelines = {}
    for model_name in ("logistic_regression", "rbf_svc"):
        classifier = baselines[model_name].named_steps["classifier"]
        pipelines[(model_name, "scaled")] = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", clone(classifier)),
            ]
        )
        pipelines[(model_name, "unscaled")] = Pipeline(
            [("classifier", clone(classifier))]
        )
    return pipelines


def create_cv_fold_assignments(
    data: ModelingData,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Return one fold assignment per training row."""
    rows = []
    for fold_index, (_, validation_indexes) in enumerate(cv_splits, start=1):
        for row_index in validation_indexes:
            rows.append(
                {
                    "cv_row_index": int(row_index),
                    "source_row_position": int(
                        data.source_row_positions.iloc[row_index]
                    ),
                    "fold": fold_index,
                }
            )
    assignments = pd.DataFrame(rows).sort_values(
        ["fold", "cv_row_index"]
    ).reset_index(drop=True)
    if not assignments.groupby("cv_row_index").size().eq(1).all():
        raise ModelingError("Each training row must appear in exactly one CV fold.")
    return assignments


SEARCH_SPACES = {
    "logistic_regression": {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__class_weight": [None, "balanced"],
    },
    "rbf_svc": {
        "classifier__C": [0.1, 1, 10, 100],
        "classifier__gamma": ["scale", 0.001, 0.01, 0.1],
        "classifier__class_weight": [None, "balanced"],
    },
    "random_forest": {
        "classifier__n_estimators": [300],
        "classifier__max_depth": [None, 15, 30],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", 0.5],
        "classifier__class_weight": [None, "balanced"],
    },
}


def fold_scores(
    model_name: str,
    cv_results: dict[str, object],
) -> pd.DataFrame:
    """Convert cross_validate output into a fold-level long table."""
    rows = []
    for fold_index in range(N_SPLITS):
        for metric in METRICS:
            rows.append(
                {
                    "model": model_name,
                    "fold": fold_index + 1,
                    "metric": metric,
                    "score": cv_results[f"test_{metric}"][fold_index],
                    "fit_time_seconds": cv_results["fit_time"][fold_index],
                    "score_time_seconds": cv_results["score_time"][fold_index],
                }
            )
    return pd.DataFrame(rows)


def summarize_fold_scores(
    folds: pd.DataFrame,
    group_columns: tuple[str, ...] = ("model",),
) -> pd.DataFrame:
    """Summarize fold scores and de-duplicated fold timing totals."""
    metric_group_columns = [*group_columns, "metric"]
    scores = (
        folds.groupby(metric_group_columns)
        .agg(
            mean=("score", "mean"),
            std=("score", lambda values: np.std(values, ddof=0)),
        )
        .unstack("metric")
    )
    scores.columns = [f"{metric}_{stat}" for stat, metric in scores.columns]

    timings = (
        folds[
            [
                *group_columns,
                "fold",
                "fit_time_seconds",
                "score_time_seconds",
            ]
        ]
        .drop_duplicates()
        .groupby(list(group_columns))
        .agg(
            fit_time_mean_seconds=("fit_time_seconds", "mean"),
            fit_time_std_seconds=(
                "fit_time_seconds",
                lambda values: np.std(values, ddof=0),
            ),
            score_time_mean_seconds=("score_time_seconds", "mean"),
            score_time_std_seconds=(
                "score_time_seconds",
                lambda values: np.std(values, ddof=0),
            ),
            total_fit_time_seconds=("fit_time_seconds", "sum"),
            total_score_time_seconds=("score_time_seconds", "sum"),
        )
    )
    timings["total_time_seconds"] = (
        timings["total_fit_time_seconds"]
        + timings["total_score_time_seconds"]
    )
    summary = scores.join(timings).reset_index()
    ordered = [
        *group_columns,
        "f1_macro_mean",
        "f1_macro_std",
        "accuracy_mean",
        "accuracy_std",
        "precision_macro_mean",
        "precision_macro_std",
        "recall_macro_mean",
        "recall_macro_std",
        "fit_time_mean_seconds",
        "fit_time_std_seconds",
        "score_time_mean_seconds",
        "score_time_std_seconds",
        "total_fit_time_seconds",
        "total_score_time_seconds",
        "total_time_seconds",
    ]
    return summary.loc[:, ordered].sort_values(
        "f1_macro_mean",
        ascending=False,
    ).reset_index(drop=True)


def evaluate_models(
    models: dict[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-validate all models on the same folds."""
    fold_tables = []
    for model_name, model in models.items():
        results = cross_validate(
            model,
            X,
            y,
            cv=cv_splits,
            scoring=scoring_metrics(),
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        fold_tables.append(fold_scores(model_name, results))
    folds = pd.concat(fold_tables, ignore_index=True)
    return folds, summarize_fold_scores(folds)


def score_predictions(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    """Calculate the four requested metrics with one fixed definition."""
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_macro": float(
            precision_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
    }


def warning_fold_counts(
    warnings_table: pd.DataFrame,
) -> pd.DataFrame:
    """Count folds with any warning and with convergence warnings."""
    rows = []
    for (model_name, condition), group in warnings_table.groupby(
        ["model", "condition"],
        sort=False,
    ):
        convergence = group["warning_type"].eq("ConvergenceWarning")
        rows.append(
            {
                "model": model_name,
                "condition": condition,
                "warning_fold_count": group["fold"].nunique(),
                "convergence_warning_fold_count": group.loc[
                    convergence,
                    "fold",
                ].nunique(),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "model",
                "condition",
                "warning_fold_count",
                "convergence_warning_fold_count",
            ]
        )
    return pd.DataFrame(rows)


def make_scaling_plot(
    comparison: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot scaled and unscaled Macro F1 on a consistent zero-to-one axis."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, row in zip(axes, comparison.itertuples(index=False)):
        means = [
            row.f1_macro_mean_unscaled,
            row.f1_macro_mean_scaled,
        ]
        errors = [
            row.f1_macro_std_unscaled,
            row.f1_macro_std_scaled,
        ]
        positions = np.arange(2)
        bars = ax.bar(
            positions,
            means,
            yerr=errors,
            capsize=5,
            color=["#E45756", "#4C78A8"],
        )
        ax.set_xticks(positions, ["Unscaled", "Scaled"])
        ax.set_ylim(0, 1)
        ax.set_title(row.model)
        ax.set_ylabel("CV Macro F1")
        ax.grid(axis="y", alpha=0.3)
        for bar, mean in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                mean + 0.015,
                f"{mean:.6f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    fig.suptitle(
        "Training-only scaling comparison: same baseline classifier parameters"
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_scaling_comparison(
    data: ModelingData,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Compare scaled and unscaled baseline LR and RBF-SVM pipelines."""
    pipelines = build_scaling_pipelines()
    fold_score_rows = []
    warning_rows = []

    for (model_name, condition), pipeline in pipelines.items():
        for fold_index, (training_indexes, validation_indexes) in enumerate(
            cv_splits,
            start=1,
        ):
            X_train = data.X.iloc[training_indexes]
            y_train = data.y.iloc[training_indexes]
            X_validation = data.X.iloc[validation_indexes]
            y_validation = data.y.iloc[validation_indexes]

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit_start = time.perf_counter()
                pipeline.fit(X_train, y_train)
                fit_time = time.perf_counter() - fit_start

                score_start = time.perf_counter()
                predictions = pipeline.predict(X_validation)
                metric_values = score_predictions(y_validation, predictions)
                score_time = time.perf_counter() - score_start

            for warning in caught:
                warning_rows.append(
                    {
                        "model": model_name,
                        "condition": condition,
                        "fold": fold_index,
                        "warning_type": type(warning.message).__name__,
                        "message": str(warning.message),
                    }
                )

            for metric, score in metric_values.items():
                fold_score_rows.append(
                    {
                        "model": model_name,
                        "condition": condition,
                        "fold": fold_index,
                        "metric": metric,
                        "score": score,
                        "fit_time_seconds": fit_time,
                        "score_time_seconds": score_time,
                    }
                )

    scaling_folds = pd.DataFrame(fold_score_rows)
    warning_columns = [
        "model",
        "condition",
        "fold",
        "warning_type",
        "message",
    ]
    warnings_table = pd.DataFrame(warning_rows, columns=warning_columns)
    scaling_long_summary = summarize_fold_scores(
        scaling_folds,
        group_columns=("model", "condition"),
    )
    warning_counts = warning_fold_counts(warnings_table)
    if warning_counts.empty:
        for column in (
            "warning_fold_count",
            "convergence_warning_fold_count",
        ):
            scaling_long_summary[column] = 0
    else:
        scaling_long_summary = scaling_long_summary.merge(
            warning_counts,
            on=["model", "condition"],
            how="left",
            validate="one_to_one",
        )
        for column in (
            "warning_fold_count",
            "convergence_warning_fold_count",
        ):
            scaling_long_summary[column] = (
                scaling_long_summary[column].fillna(0).astype(int)
            )

    existing_baseline = pd.read_csv(
        output_dir / "modeling_baseline_fold_scores.csv"
    )
    reference = existing_baseline.loc[
        existing_baseline["model"].isin(["logistic_regression", "rbf_svc"]),
        ["model", "fold", "metric", "score"],
    ].rename(columns={"score": "reference_score"})
    scaled_scores = scaling_folds.loc[
        scaling_folds["condition"].eq("scaled"),
        ["model", "fold", "metric", "score"],
    ]
    score_check = reference.merge(
        scaled_scores,
        on=["model", "fold", "metric"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not score_check["_merge"].eq("both").all() or not np.allclose(
        score_check["reference_score"],
        score_check["score"],
        rtol=0,
        atol=1e-12,
    ):
        raise ModelingError(
            "Scaled baseline scores do not reproduce the saved fold scores."
        )

    scaled = scaling_long_summary.loc[
        scaling_long_summary["condition"].eq("scaled")
    ].set_index("model")
    unscaled = scaling_long_summary.loc[
        scaling_long_summary["condition"].eq("unscaled")
    ].set_index("model")

    comparison_rows = []
    for model_name in ("logistic_regression", "rbf_svc"):
        row = {"model": model_name}
        for metric in METRICS:
            row[f"{metric}_mean_scaled"] = scaled.loc[
                model_name,
                f"{metric}_mean",
            ]
            row[f"{metric}_mean_unscaled"] = unscaled.loc[
                model_name,
                f"{metric}_mean",
            ]
            row[f"{metric}_std_scaled"] = scaled.loc[
                model_name,
                f"{metric}_std",
            ]
            row[f"{metric}_std_unscaled"] = unscaled.loc[
                model_name,
                f"{metric}_std",
            ]
        row["f1_macro_difference_scaled_minus_unscaled"] = (
            row["f1_macro_mean_scaled"] - row["f1_macro_mean_unscaled"]
        )
        for timing in (
            "fit_time_mean_seconds",
            "score_time_mean_seconds",
            "total_fit_time_seconds",
            "total_score_time_seconds",
            "total_time_seconds",
        ):
            row[f"{timing}_scaled"] = scaled.loc[model_name, timing]
            row[f"{timing}_unscaled"] = unscaled.loc[model_name, timing]
        row["warning_fold_count_scaled"] = int(
            scaled.loc[model_name, "warning_fold_count"]
        )
        row["warning_fold_count_unscaled"] = int(
            unscaled.loc[model_name, "warning_fold_count"]
        )
        row["convergence_warning_fold_count_scaled"] = int(
            scaled.loc[model_name, "convergence_warning_fold_count"]
        )
        row["convergence_warning_fold_count_unscaled"] = int(
            unscaled.loc[model_name, "convergence_warning_fold_count"]
        )
        comparison_rows.append(row)
    comparison = pd.DataFrame(comparison_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    scaling_folds.to_csv(
        output_dir / "modeling_scaling_fold_scores.csv",
        index=False,
    )
    comparison.to_csv(
        output_dir / "modeling_scaling_summary.csv",
        index=False,
    )
    warnings_table.to_csv(
        output_dir / "modeling_scaling_warnings.csv",
        index=False,
    )
    make_scaling_plot(
        comparison,
        output_dir / "modeling_scaling_comparison.png",
    )
    return {
        "scaling_folds": scaling_folds,
        "scaling_summary": comparison,
        "scaling_long_summary": scaling_long_summary,
        "scaling_warnings": warnings_table,
    }


def serialize_search_results(
    search_results: pd.DataFrame,
    model_name: str,
) -> pd.DataFrame:
    """Make GridSearchCV results deterministic and CSV friendly."""
    results = search_results.copy()
    if "params" in results:
        results["params"] = results["params"].apply(
            lambda params: json.dumps(params, sort_keys=True)
        )
    results.insert(0, "model", model_name)
    return results.sort_values("rank_test_f1_macro")


def run_grid_search(
    model_name: str,
    base_model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[GridSearchCV, pd.DataFrame]:
    """Run the requested parameter grid using the shared folds."""
    search = GridSearchCV(
        estimator=base_model,
        param_grid=SEARCH_SPACES[model_name],
        scoring=scoring_metrics(),
        refit="f1_macro",
        cv=cv_splits,
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(X, y)
    return search, serialize_search_results(
        pd.DataFrame(search.cv_results_),
        model_name,
    )


def save_environment(output_path: Path) -> pd.DataFrame:
    """Save the actual software versions used by the modeling run."""
    import matplotlib as mpl

    environment = pd.DataFrame(
        [
            {"package": "Python", "version": platform.python_version()},
            {"package": "numpy", "version": np.__version__},
            {"package": "pandas", "version": pd.__version__},
            {"package": "scikit-learn", "version": sklearn.__version__},
            {"package": "joblib", "version": joblib.__version__},
            {"package": "matplotlib", "version": mpl.__version__},
            {"package": "platform", "version": platform.platform()},
        ]
    )
    environment.to_csv(output_path, index=False)
    return environment


def make_comparison_plot(
    comparison: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot CV Macro F1 means with standard deviation bars."""
    plot_data = comparison.sort_values("f1_macro_mean").copy()
    labels = plot_data["label"].tolist()
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.barh(
        np.arange(len(plot_data)),
        plot_data["f1_macro_mean"],
        xerr=plot_data["f1_macro_std"],
        capsize=4,
        color=[
            "#8C8C8C" if row.stage == "baseline" else "#4C78A8"
            for row in plot_data.itertuples(index=False)
        ],
    )
    ax.set_yticks(np.arange(len(plot_data)), labels=labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel("CV Macro F1 mean (error bars: fold standard deviation)")
    ax.set_title("Training-only CV comparison: baseline and tuned models")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def build_comparison_table(
    baseline_summary: pd.DataFrame,
    tuned_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Combine baseline and tuned summaries with explicit stage labels."""
    baseline_comparison = baseline_summary.copy()
    baseline_comparison["stage"] = "baseline"
    baseline_comparison["source_model"] = baseline_comparison["model"]
    baseline_comparison["label"] = (
        baseline_comparison["model"] + " (baseline)"
    )

    tuned_comparison = tuned_summary.copy()
    tuned_comparison["stage"] = "tuned"
    tuned_comparison["label"] = tuned_comparison["source_model"] + " (tuned)"
    shared_columns = list(baseline_comparison.columns)
    return pd.concat(
        [
            baseline_comparison.loc[:, shared_columns],
            tuned_comparison.loc[:, shared_columns],
        ],
        ignore_index=True,
    )


def update_settings(
    settings_path: Path,
    updates: dict[str, object],
) -> pd.DataFrame:
    """Update key-value settings while preserving existing entries."""
    settings = pd.read_csv(settings_path)
    settings_map = dict(zip(settings["setting"], settings["value"]))
    settings_map.update({key: str(value) for key, value in updates.items()})
    updated = pd.DataFrame(
        [
            {"setting": key, "value": value}
            for key, value in settings_map.items()
        ]
    )
    updated.to_csv(settings_path, index=False)
    return updated


def refresh_existing_summaries(
    output_dir: Path,
) -> dict[str, object]:
    """Recompute summaries from saved fold scores without retraining models."""
    baseline_folds = pd.read_csv(
        output_dir / "modeling_baseline_fold_scores.csv"
    )
    tuned_folds = pd.read_csv(
        output_dir / "modeling_tuned_fold_scores.csv"
    )
    baseline_summary = summarize_fold_scores(baseline_folds)
    tuned_summary = summarize_fold_scores(tuned_folds)
    tuned_summary["source_model"] = tuned_summary["model"].str.removesuffix(
        "_tuned"
    )
    tuned_summary = tuned_summary.sort_values(
        "f1_macro_mean",
        ascending=False,
    ).reset_index(drop=True)
    comparison = build_comparison_table(
        baseline_summary,
        tuned_summary,
    )

    baseline_summary.to_csv(
        output_dir / "modeling_baseline_summary.csv",
        index=False,
    )
    tuned_summary.to_csv(
        output_dir / "modeling_tuned_summary.csv",
        index=False,
    )
    comparison.to_csv(
        output_dir / "modeling_comparison.csv",
        index=False,
    )
    make_comparison_plot(
        comparison,
        output_dir / "modeling_cv_macro_f1.png",
    )

    selected_path = output_dir / "modeling_selected_model.json"
    selected_metadata = json.loads(selected_path.read_text(encoding="utf-8"))
    test_metadata_path = output_dir / "test_evaluation_metadata.json"
    pipeline_hash = sha256_file(
        output_dir / "models" / "selected_pipeline.joblib"
    )
    test_evaluated = False
    if test_metadata_path.exists():
        try:
            test_metadata = json.loads(
                test_metadata_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            test_metadata = {}
        test_evaluated = bool(
            test_metadata.get("test_evaluated")
            and test_metadata.get("model_sha256") == pipeline_hash
        )
    selected_key = f"{selected_metadata['selected_model']}_tuned"
    selected_row = tuned_summary.loc[
        tuned_summary["model"].eq(selected_key)
    ].iloc[0]
    selected_metadata.update(
        {
            "selected_cv_f1_macro_mean": float(
                selected_row["f1_macro_mean"]
            ),
            "selected_cv_f1_macro_std": float(
                selected_row["f1_macro_std"]
            ),
            "selected_cv_accuracy_mean": float(
                selected_row["accuracy_mean"]
            ),
            "fold_std_ddof": 0,
            "timing_definition": (
                "Sum of the five CV fit times plus the five CV score times."
            ),
            "test_evaluated": test_evaluated,
            "test_evaluation_metadata": (
                str(test_metadata_path.resolve())
                if test_evaluated
                else None
            ),
        }
    )
    selected_path.write_text(
        json.dumps(selected_metadata, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    settings = update_settings(
        output_dir / "modeling_settings.csv",
        {
            "fold_score_std_ddof": 0,
            "timing_definition": (
                "sum of five CV fit times plus five CV score times"
            ),
            "test_evaluated": test_evaluated,
            "test_evaluation_status": (
                "completed" if test_evaluated else "not_completed"
            ),
        },
    )
    return {
        "baseline_folds": baseline_folds,
        "baseline_summary": baseline_summary,
        "tuned_folds": tuned_folds,
        "tuned_summary": tuned_summary,
        "comparison": comparison,
        "selected_metadata": selected_metadata,
        "settings": settings,
    }


def run_training_analysis(
    processed_path: Path = DEFAULT_PROCESSED_DATA,
    assignments_path: Path = DEFAULT_ASSIGNMENTS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, object]:
    """Refresh saved summaries and run only the new scaling comparison."""
    data = load_training_data(processed_path, assignments_path)
    cv_splits = make_cv_splits(data.y)
    generated_folds = create_cv_fold_assignments(data, cv_splits)
    saved_folds = pd.read_csv(
        output_dir / "modeling_cv_fold_assignments.csv"
    ).sort_values(["fold", "cv_row_index"]).reset_index(drop=True)
    comparison_columns = ["cv_row_index", "source_row_position", "fold"]
    if not generated_folds.loc[:, comparison_columns].equals(
        saved_folds.loc[:, comparison_columns]
    ):
        raise ModelingError(
            "The generated CV folds do not match the saved fold assignments."
        )

    pipeline_path = output_dir / "models" / "selected_pipeline.joblib"
    pipeline_hash_before = sha256_file(pipeline_path)
    refreshed = refresh_existing_summaries(output_dir)
    scaling = run_scaling_comparison(data, cv_splits, output_dir)
    pipeline_hash_after = sha256_file(pipeline_path)
    if pipeline_hash_after != pipeline_hash_before:
        raise ModelingError("The selected pipeline changed during this comparison.")

    settings = update_settings(
        output_dir / "modeling_settings.csv",
        {
            "scaling_experiment": (
                "Baseline LR and RBF-SVM with and without StandardScaler"
            ),
            "scaling_uses_tuned_parameters": False,
            "selected_pipeline_modified": False,
            "selected_pipeline_sha256": pipeline_hash_after,
        },
    )
    return {
        "data": data,
        "cv_splits": cv_splits,
        "cv_fold_assignments": generated_folds,
        **refreshed,
        **scaling,
        "settings": settings,
        "selected_pipeline_sha256": pipeline_hash_after,
    }


def load_training_analysis_results(
    processed_path: Path = DEFAULT_PROCESSED_DATA,
    assignments_path: Path = DEFAULT_ASSIGNMENTS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, object]:
    """Load and validate saved comparison results without retraining models."""
    data = load_training_data(processed_path, assignments_path)
    cv_splits = make_cv_splits(data.y)
    generated_folds = create_cv_fold_assignments(data, cv_splits)
    saved_folds = pd.read_csv(
        output_dir / "modeling_cv_fold_assignments.csv"
    ).sort_values(["fold", "cv_row_index"]).reset_index(drop=True)
    comparison_columns = ["cv_row_index", "source_row_position", "fold"]
    if not generated_folds.loc[:, comparison_columns].equals(
        saved_folds.loc[:, comparison_columns]
    ):
        raise ModelingError(
            "The generated CV folds do not match the saved fold assignments."
        )

    pipeline_path = output_dir / "models" / "selected_pipeline.joblib"
    pipeline_hash = sha256_file(pipeline_path)
    refreshed = refresh_existing_summaries(output_dir)
    scaling_folds = pd.read_csv(
        output_dir / "modeling_scaling_fold_scores.csv"
    )
    scaling_summary = pd.read_csv(
        output_dir / "modeling_scaling_summary.csv"
    )
    scaling_warnings = pd.read_csv(
        output_dir / "modeling_scaling_warnings.csv"
    )
    required_warning_columns = [
        "model",
        "condition",
        "fold",
        "warning_type",
        "message",
    ]
    if list(scaling_warnings.columns) != required_warning_columns:
        raise ModelingError("Scaling warning table has unexpected columns.")
    if set(scaling_folds["model"]) != {"logistic_regression", "rbf_svc"}:
        raise ModelingError("Scaling results contain unexpected models.")
    if set(scaling_folds["condition"]) != {"scaled", "unscaled"}:
        raise ModelingError("Scaling results contain unexpected conditions.")
    if scaling_folds.groupby(["model", "condition", "fold"]).ngroups != 20:
        raise ModelingError("Scaling results must contain four conditions x five folds.")

    recording_settings = pd.read_csv(output_dir / "modeling_settings.csv")
    settings_map = dict(
        zip(recording_settings["setting"], recording_settings["value"])
    )
    if str(settings_map.get("selected_pipeline_sha256")) != pipeline_hash:
        raise ModelingError("Saved pipeline hash does not match modeling settings.")
    test_metadata_path = output_dir / "test_evaluation_metadata.json"
    expected_test_status = False
    if test_metadata_path.exists():
        test_metadata = json.loads(
            test_metadata_path.read_text(encoding="utf-8")
        )
        expected_test_status = bool(
            test_metadata.get("test_evaluated")
            and test_metadata.get("model_sha256") == pipeline_hash
        )
    if (
        str(settings_map.get("test_evaluated")).lower()
        != str(expected_test_status).lower()
    ):
        raise ModelingError("Persisted test-evaluation status is inconsistent.")

    return {
        "data": data,
        "cv_splits": cv_splits,
        "cv_fold_assignments": generated_folds,
        **refreshed,
        "scaling_folds": scaling_folds,
        "scaling_summary": scaling_summary,
        "scaling_warnings": scaling_warnings,
        "settings": recording_settings,
        "selected_pipeline_sha256": pipeline_hash,
    }


def run_modeling(
    processed_path: Path = DEFAULT_PROCESSED_DATA,
    assignments_path: Path = DEFAULT_ASSIGNMENTS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, object]:
    """Run baseline comparison, tuning, final selection, and output writing."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    data = load_training_data(processed_path, assignments_path)
    cv_splits = make_cv_splits(data.y)
    cv_fold_assignments = create_cv_fold_assignments(data, cv_splits)

    initial_models = build_initial_models()
    baseline_folds, baseline_summary = evaluate_models(
        initial_models,
        data.X,
        data.y,
        cv_splits,
    )
    candidates = (
        baseline_summary.loc[baseline_summary["model"].ne("dummy")]
        .head(2)
        .reset_index(drop=True)
    )
    if len(candidates) != 2:
        raise ModelingError("Exactly two non-Dummy candidates must be selected.")

    search_objects = {}
    search_tables = []
    best_rows = []
    tuned_fold_tables = []
    tuned_summaries = []
    for model_name in candidates["model"]:
        search, search_results = run_grid_search(
            model_name,
            clone(initial_models[model_name]),
            data.X,
            data.y,
            cv_splits,
        )
        search_objects[model_name] = search
        search_tables.append(search_results)
        search_results.to_csv(
            output_dir / f"modeling_grid_search_{model_name}.csv",
            index=False,
        )
        best_search_row = search_results.loc[
            search_results["rank_test_f1_macro"].eq(1)
        ].iloc[0]
        best_rows.append(
            {
                "model": model_name,
                "best_cv_f1_macro": search.best_score_,
                "best_params": json.dumps(search.best_params_, sort_keys=True),
                "candidate_count": int(search_results.shape[0]),
                "mean_fit_time_seconds": float(
                    best_search_row["mean_fit_time"]
                ),
                "mean_score_time_seconds": float(
                    best_search_row["mean_score_time"]
                ),
            }
        )

        tuned_pipeline = clone(search.best_estimator_)
        tuned_results = cross_validate(
            tuned_pipeline,
            data.X,
            data.y,
            cv=cv_splits,
            scoring=scoring_metrics(),
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        tuned_folds = fold_scores(f"{model_name}_tuned", tuned_results)
        tuned_fold_tables.append(tuned_folds)
        tuned_summary = summarize_fold_scores(tuned_folds)
        tuned_summary["source_model"] = model_name
        tuned_summaries.append(tuned_summary)

    search_best = pd.DataFrame(best_rows).sort_values(
        "best_cv_f1_macro",
        ascending=False,
    )
    all_search_results = pd.concat(search_tables, ignore_index=True)
    tuned_folds = pd.concat(tuned_fold_tables, ignore_index=True)
    tuned_summary = (
        pd.concat(tuned_summaries, ignore_index=True)
        .sort_values("f1_macro_mean", ascending=False)
        .reset_index(drop=True)
    )

    comparison = build_comparison_table(
        baseline_summary,
        tuned_summary,
    )

    selected_row = tuned_summary.iloc[0]
    selected_model = str(selected_row["source_model"])
    selected_search = search_objects[selected_model]
    selected_pipeline = clone(selected_search.best_estimator_)
    selected_pipeline.fit(data.X, data.y)
    joblib.dump(selected_pipeline, model_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    data.validation.to_csv(
        output_dir / "modeling_input_validation.csv",
        index=False,
    )
    pd.DataFrame(
        {
            "feature_index": np.arange(1, len(FEATURE_COLUMNS) + 1),
            "feature_name": FEATURE_COLUMNS,
        }
    ).to_csv(output_dir / "modeling_feature_columns.csv", index=False)
    cv_fold_assignments.to_csv(
        output_dir / "modeling_cv_fold_assignments.csv",
        index=False,
    )
    baseline_folds.to_csv(
        output_dir / "modeling_baseline_fold_scores.csv",
        index=False,
    )
    baseline_summary.to_csv(
        output_dir / "modeling_baseline_summary.csv",
        index=False,
    )
    all_search_results.to_csv(
        output_dir / "modeling_grid_search_results_all.csv",
        index=False,
    )
    search_best.to_csv(
        output_dir / "modeling_grid_search_best.csv",
        index=False,
    )
    tuned_folds.to_csv(
        output_dir / "modeling_tuned_fold_scores.csv",
        index=False,
    )
    tuned_summary.to_csv(
        output_dir / "modeling_tuned_summary.csv",
        index=False,
    )
    comparison.to_csv(
        output_dir / "modeling_comparison.csv",
        index=False,
    )
    make_comparison_plot(
        comparison,
        output_dir / "modeling_cv_macro_f1.png",
    )
    environment = save_environment(
        output_dir / "modeling_environment.csv"
    )

    settings = pd.DataFrame(
        [
            {"setting": "processed_data", "value": str(processed_path.resolve())},
            {"setting": "split_assignments", "value": str(assignments_path.resolve())},
            {"setting": "training_rows", "value": len(data.X)},
            {"setting": "feature_count", "value": len(FEATURE_COLUMNS)},
            {"setting": "class_labels", "value": "; ".join(sorted(data.y.unique()))},
            {"setting": "cv", "value": "StratifiedKFold"},
            {"setting": "n_splits", "value": N_SPLITS},
            {"setting": "shuffle", "value": True},
            {"setting": "random_state", "value": RANDOM_STATE},
            {"setting": "primary_metric", "value": PRIMARY_METRIC},
            {"setting": "zero_division", "value": 0},
            {"setting": "inner_jobs", "value": 1},
            {"setting": "fold_score_std_ddof", "value": 0},
            {
                "setting": "timing_definition",
                "value": "sum of five CV fit times plus five CV score times",
            },
            {"setting": "test_evaluated", "value": False},
        ]
    )
    settings.to_csv(output_dir / "modeling_settings.csv", index=False)

    selected_metadata = {
        "selected_model": selected_model,
        "selected_label": f"{selected_model}_tuned",
        "selected_cv_f1_macro_mean": float(selected_row["f1_macro_mean"]),
        "selected_cv_f1_macro_std": float(selected_row["f1_macro_std"]),
        "selected_cv_accuracy_mean": float(selected_row["accuracy_mean"]),
        "best_params": selected_search.best_params_,
        "feature_columns": list(FEATURE_COLUMNS),
        "training_rows": len(data.X),
        "class_labels": sorted(data.y.unique()),
        "model_path": str(model_path.resolve()),
        "fold_std_ddof": 0,
        "timing_definition": (
            "Sum of the five CV fit times plus the five CV score times."
        ),
        "test_evaluated": False,
        "note": (
            "The selected pipeline was fitted on all training rows. "
            "No test predictions or test scores were produced."
        ),
    }
    (output_dir / "modeling_selected_model.json").write_text(
        json.dumps(selected_metadata, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )

    return {
        "data": data,
        "cv_splits": cv_splits,
        "cv_fold_assignments": cv_fold_assignments,
        "baseline_folds": baseline_folds,
        "baseline_summary": baseline_summary,
        "candidates": candidates,
        "search_tables": search_tables,
        "search_best": search_best,
        "tuned_folds": tuned_folds,
        "tuned_summary": tuned_summary,
        "comparison": comparison,
        "environment": environment,
        "settings": settings,
        "selected_metadata": selected_metadata,
        "selected_pipeline": selected_pipeline,
    }


def print_summary(artifacts: dict[str, object]) -> None:
    """Print the principal training-only results."""
    baseline = artifacts["baseline_summary"]
    search_best = artifacts["search_best"]
    tuned = artifacts["tuned_summary"]
    selected = artifacts["selected_metadata"]

    print("DRY BEAN TRAINING-ONLY MODEL COMPARISON")
    print("Test partition: reserved; no predictions or scores produced")
    print(f"Training rows: {len(artifacts['data'].X):,}")
    print(f"Model inputs: {len(FEATURE_COLUMNS)} original predictors")
    print("\nBaseline CV summary:")
    print(baseline.to_string(index=False))
    print("\nGrid search best results:")
    print(search_best.to_string(index=False))
    print("\nTuned CV summary:")
    print(tuned.to_string(index=False))
    print("\nSelected model:")
    print(f"  {selected['selected_model']}")
    print(f"  Params: {selected['best_params']}")
    print(
        "  CV Macro F1: "
        f"{selected['selected_cv_f1_macro_mean']:.6f} "
        f"+/- {selected['selected_cv_f1_macro_std']:.6f} (fold std)"
    )
    print(f"  Pipeline: {selected['model_path']}")
    print("  Test evaluation: not performed")


def print_training_analysis_summary(artifacts: dict[str, object]) -> None:
    """Print corrected summaries and the new scaling comparison."""
    print("DRY BEAN TRAINING-ONLY SCALING ANALYSIS")
    print("Test partition: reserved; no predictions or scores produced")
    print(f"Training rows: {len(artifacts['data'].X):,}")
    print("Fold standard deviations use ddof=0.")
    print("Total time is the sum of fit and score time over five CV folds.")
    print("\nCorrected baseline summary:")
    print(artifacts["baseline_summary"].to_string(index=False))
    print("\nCorrected tuned summary:")
    print(artifacts["tuned_summary"].to_string(index=False))
    print("\nScaling comparison:")
    print(artifacts["scaling_summary"].to_string(index=False))
    print(
        f"\nRecorded warning rows: "
        f"{len(artifacts['scaling_warnings']):,}"
    )
    print(
        "Convergence-warning fold counts: "
        f"{artifacts['scaling_summary'][[
            'model',
            'convergence_warning_fold_count_scaled',
            'convergence_warning_fold_count_unscaled',
        ]].to_dict(orient='records')}"
    )
    print(
        "Selected pipeline SHA-256: "
        f"{artifacts['selected_pipeline_sha256']}"
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and tune Dry Bean models on the training partition only."
    )
    parser.add_argument(
        "--processed-data",
        type=Path,
        default=DEFAULT_PROCESSED_DATA,
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        default=DEFAULT_ASSIGNMENTS,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
    )
    parser.add_argument(
        "--full-run",
        action="store_true",
        help=(
            "Retrain all baseline/tuned models and rewrite the selected pipeline. "
            "By default, saved CV scores are reused and only the scaling "
            "comparison is computed."
        ),
    )
    return parser.parse_args()


def main() -> int:
    """Run modeling and return a process exit status."""
    args = parse_args()
    try:
        if args.full_run:
            full_artifacts = run_modeling(
                processed_path=args.processed_data,
                assignments_path=args.assignments,
                output_dir=args.output_dir,
                model_path=args.model_path,
            )
            print_summary(full_artifacts)
        artifacts = run_training_analysis(
            processed_path=args.processed_data,
            assignments_path=args.assignments,
            output_dir=args.output_dir,
        )
        print_training_analysis_summary(artifacts)
    except (ModelingError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
