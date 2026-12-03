#!/usr/bin/env python3
"""Print a reproducible audit of the UCI Dry Bean dataset workbook."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from zipfile import BadZipFile

import pandas as pd


SHEET_NAME = "Dry_Beans_Dataset"
CLASS_COLUMN = "Class"
AREA_COLUMN = "Area"
CORRELATION_PAIRS = (
    ("Area", "ConvexArea"),
    ("Compactness", "ShapeFactor3"),
    ("Perimeter", "EquivDiameter"),
    ("AspectRation", "Compactness"),
)
DEFAULT_DUPLICATE_SAMPLE_SIZE = 5


class AuditError(Exception):
    """An expected error that should be shown without a traceback."""


def load_data(workbook_path: Path) -> pd.DataFrame:
    """Load the Dry Bean worksheet without modifying the workbook."""
    if not workbook_path.exists():
        raise AuditError(f"Workbook not found: {workbook_path}")
    if not workbook_path.is_file():
        raise AuditError(f"Workbook path is not a file: {workbook_path}")

    try:
        data = pd.read_excel(
            workbook_path,
            sheet_name=SHEET_NAME,
            engine="openpyxl",
        )
    except (BadZipFile, KeyError, OSError, ValueError) as exc:
        raise AuditError(
            f"Could not read sheet '{SHEET_NAME}' from {workbook_path}: {exc}"
        ) from exc

    if CLASS_COLUMN not in data.columns:
        raise AuditError(
            f"Required column '{CLASS_COLUMN}' is missing. "
            f"Found columns: {list(data.columns)!r}"
        )
    return data


def print_schema(data: pd.DataFrame) -> None:
    """Print dimensions, original names, types, and missing-value counts."""
    print(f"Dataset dimensions: {data.shape[0]:,} rows x {data.shape[1]:,} columns")
    print(f"Missing cells (all columns): {int(data.isna().sum().sum()):,}")

    print("\nColumn names (original order):")
    for position, column in enumerate(data.columns, start=1):
        print(f"{position:>2}. {column!r}")

    schema = pd.DataFrame(
        {
            "data_type": data.dtypes.astype(str),
            "missing_values": data.isna().sum(),
        }
    )
    schema.index.name = "column_name"
    print("\nData types and missing values:")
    print(schema.to_string())


def print_class_summary(data: pd.DataFrame) -> None:
    """Print class counts and their proportion of all rows."""
    counts = data[CLASS_COLUMN].value_counts(dropna=False)
    summary = pd.DataFrame(
        {
            "count": counts,
            "proportion": counts / len(data),
        }
    )
    summary.index.name = CLASS_COLUMN

    print(f"\nClass counts and proportions ({len(counts)} classes):")
    print(summary.to_string(formatters={"proportion": "{:.6f}".format}))


def excel_row_number(index_label: object, data: pd.DataFrame) -> int:
    """Convert a DataFrame index label to its Excel worksheet row."""
    return int(data.index.get_loc(index_label)) + 2


def print_complete_duplicates(
    data: pd.DataFrame,
    show_all_duplicates: bool = False,
) -> None:
    """Print rows after the first occurrence in each complete duplicate group."""
    duplicate_groups = 0
    duplicate_rows_beyond_first = 0
    all_columns = list(data.columns)
    duplicate_records = []

    print("\nComplete duplicate rows beyond the first occurrence:")
    for _, group in data.groupby(all_columns, dropna=False, sort=False):
        if len(group) < 2:
            continue

        duplicate_groups += 1
        first_row = excel_row_number(group.index[0], data)
        for index_label, row in group.iloc[1:].iterrows():
            duplicate_rows_beyond_first += 1
            duplicate_row = excel_row_number(index_label, data)
            duplicate_records.append(
                {
                    "excel_row": duplicate_row,
                    "first_match_excel_row": first_row,
                    **row.to_dict(),
                }
            )

    rows_in_duplicate_groups = int(data.duplicated(keep=False).sum())
    if duplicate_rows_beyond_first == 0:
        print("  None")
    else:
        displayed_records = (
            duplicate_records
            if show_all_duplicates
            else duplicate_records[:DEFAULT_DUPLICATE_SAMPLE_SIZE]
        )
        print(
            f"Deterministic sample ({len(displayed_records):,} of "
            f"{duplicate_rows_beyond_first:,} rows):"
        )
        print(pd.DataFrame(displayed_records).to_csv(index=False), end="")
        if not show_all_duplicates:
            print(
                "Use --show-all-duplicates to print every duplicate row "
                "beyond the first occurrence."
            )
    print(f"\nDuplicate groups: {duplicate_groups:,}")
    print(f"Duplicate rows beyond the first occurrence: "
          f"{duplicate_rows_beyond_first:,}")
    print(f"Rows participating in complete duplicate groups: "
          f"{rows_in_duplicate_groups:,}")


def print_conflicting_profiles(data: pd.DataFrame) -> None:
    """Print predictor profiles that are identical but have different classes."""
    predictors = [column for column in data.columns if column != CLASS_COLUMN]
    conflicting_profiles = 0
    conflicting_rows = 0

    print("\nIdentical predictor profiles with conflicting class labels:")
    print(f"Predictors compared ({len(predictors)}): {predictors!r}")

    for _, group in data.groupby(predictors, dropna=False, sort=False):
        labels = group[CLASS_COLUMN].unique()
        if len(labels) < 2:
            continue

        conflicting_profiles += 1
        conflicting_rows += len(group)
        print(f"\nConflicting profile {conflicting_profiles}:")
        for index_label, row in group.iterrows():
            print(
                f"  Excel row {excel_row_number(index_label, data)}: "
                f"{CLASS_COLUMN}={row[CLASS_COLUMN]!r}"
            )

    if conflicting_profiles == 0:
        print("  None")
    print(f"\nConflicting predictor profiles: {conflicting_profiles:,}")
    print(f"Rows in conflicting profiles: {conflicting_rows:,}")


def print_descriptive_statistics(data: pd.DataFrame) -> None:
    """Print descriptive statistics for all numeric columns."""
    numeric_data = data.select_dtypes(include="number")
    print("\nDescriptive statistics for numeric columns:")
    if numeric_data.empty:
        print("  No numeric columns found.")
        return
    print(numeric_data.describe().T.to_string())


def print_correlations(data: pd.DataFrame) -> None:
    """Print the requested pairwise Pearson correlations."""
    results = []
    for left, right in CORRELATION_PAIRS:
        for column in (left, right):
            if column not in data.columns or not pd.api.types.is_numeric_dtype(
                data[column]
            ):
                raise AuditError(
                    f"Column '{column}' must exist and be numeric for Pearson "
                    f"correlation of {left!r} and {right!r}."
                )
        results.append(
            {
                "column_1": left,
                "column_2": right,
                "pearson_r": data[left].corr(data[right], method="pearson"),
            }
        )

    print("\nRequested Pearson correlations:")
    print(pd.DataFrame(results).to_string(index=False))


def print_area_outliers(data: pd.DataFrame) -> None:
    """Print global Area quartiles, IQR bounds, and flags by class."""
    if AREA_COLUMN not in data.columns or not pd.api.types.is_numeric_dtype(
        data[AREA_COLUMN]
    ):
        raise AuditError(f"Column '{AREA_COLUMN}' must exist and be numeric.")

    q1 = data[AREA_COLUMN].quantile(0.25)
    q3 = data[AREA_COLUMN].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    flagged = (data[AREA_COLUMN] < lower_bound) | (
        data[AREA_COLUMN] > upper_bound
    )

    print("\nGlobal Area quartiles and 1.5 IQR bounds:")
    print(f"  Q1:            {q1:,.6f}  (rounded: {q1:,.0f})")
    print(f"  Q3:            {q3:,.6f}  (rounded: {q3:,.0f})")
    print(f"  IQR:           {iqr:,.6f}  (rounded: {iqr:,.0f})")
    print(f"  Lower bound:   {lower_bound:,.6f}  (rounded: {lower_bound:,.0f})")
    print(f"  Upper bound:   {upper_bound:,.6f}  (rounded: {upper_bound:,.0f})")

    class_order = data[CLASS_COLUMN].value_counts(dropna=False).index
    class_totals = data[CLASS_COLUMN].value_counts(dropna=False)
    flag_counts = (
        data.loc[flagged, CLASS_COLUMN]
        .value_counts(dropna=False)
        .reindex(class_order, fill_value=0)
    )
    by_class = pd.DataFrame(
        {
            "class_rows": class_totals,
            "flagged_rows": flag_counts,
            "flagged_proportion": flag_counts / class_totals,
        }
    )
    by_class.index.name = CLASS_COLUMN

    print("\nArea flags outside the 1.5 IQR bounds, by class:")
    print(
        by_class.to_string(
            formatters={"flagged_proportion": "{:.6f}".format}
        )
    )
    print(f"\nTotal flagged Area observations: {int(flagged.sum()):,}")


def audit(workbook_path: Path, show_all_duplicates: bool = False) -> None:
    """Run every requested audit section."""
    data = load_data(workbook_path)

    print("DRY BEAN DATASET AUDIT")
    print(f"Workbook: {workbook_path.resolve()}")
    print(f"Sheet: {SHEET_NAME}")
    print()
    print_schema(data)
    print_class_summary(data)
    print_complete_duplicates(data, show_all_duplicates=show_all_duplicates)
    print_conflicting_profiles(data)
    print_descriptive_statistics(data)
    print_correlations(data)
    print_area_outliers(data)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Audit the UCI Dry Bean Excel workbook without modifying it."
    )
    parser.add_argument(
        "workbook",
        type=Path,
        help="Path to Dry_Bean_Dataset.xlsx",
    )
    parser.add_argument(
        "--show-all-duplicates",
        action="store_true",
        help="Print every complete duplicate row beyond its first occurrence.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the audit and return a process exit status."""
    args = parse_args()

    try:
        with pd.option_context("display.width", 200, "display.max_columns", None):
            audit(args.workbook, show_all_duplicates=args.show_all_duplicates)
    except AuditError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
