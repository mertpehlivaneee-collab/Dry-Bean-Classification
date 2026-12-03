#!/usr/bin/env python3
"""Create the canonical deduplicated Dry Bean dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import pandas as pd


SHEET_NAME = "Dry_Beans_Dataset"
CLASS_COLUMN = "Class"
EXPECTED_PREDICTORS = 16
EXPECTED_RAW_ROWS = 13_611
EXPECTED_CLEAN_ROWS = 13_543
EXPECTED_DUPLICATE_GROUPS = 68
EXPECTED_DUPLICATE_ROWS = 136
EXPECTED_REMOVED_ROWS = 68
EXPECTED_CLASS_COUNTS_BEFORE = {
    "DERMASON": 3_546,
    "SIRA": 2_636,
    "SEKER": 2_027,
    "HOROZ": 1_928,
    "CALI": 1_630,
    "BARBUNYA": 1_322,
    "BOMBAY": 522,
}
EXPECTED_CLASS_COUNTS_AFTER = {
    **EXPECTED_CLASS_COUNTS_BEFORE,
    "HOROZ": 1_860,
}

DEFAULT_PROCESSED_DATA = Path("data/processed/dry_bean_clean.csv")
DEFAULT_METADATA = Path("data/processed/dry_bean_clean_metadata.json")
DEFAULT_REPORT = Path("results/cleaning_class_counts.csv")
DEFAULT_CHECKS = Path("results/cleaning_checks.csv")


class CleaningError(Exception):
    """An expected validation error that should be shown without a traceback."""


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_data(workbook_path: Path) -> tuple[pd.DataFrame, str]:
    """Read the raw workbook and ensure it is unchanged during the read."""
    if not workbook_path.exists():
        raise CleaningError(f"Workbook not found: {workbook_path}")
    if not workbook_path.is_file():
        raise CleaningError(f"Workbook path is not a file: {workbook_path}")

    source_hash_before = sha256_file(workbook_path)
    try:
        data = pd.read_excel(
            workbook_path,
            sheet_name=SHEET_NAME,
            engine="openpyxl",
        )
    except (BadZipFile, KeyError, OSError, ValueError) as exc:
        raise CleaningError(
            f"Could not read sheet '{SHEET_NAME}' from {workbook_path}: {exc}"
        ) from exc
    source_hash_after = sha256_file(workbook_path)
    if source_hash_before != source_hash_after:
        raise CleaningError("Raw workbook changed while it was being read.")

    if CLASS_COLUMN not in data.columns:
        raise CleaningError(f"Required column '{CLASS_COLUMN}' is missing.")
    predictors = [column for column in data.columns if column != CLASS_COLUMN]
    if len(predictors) != EXPECTED_PREDICTORS:
        raise CleaningError(
            f"Expected {EXPECTED_PREDICTORS} predictors, found {len(predictors)}."
        )
    return data, source_hash_before


def validate_duplicates(data: pd.DataFrame) -> dict[str, int]:
    """Validate complete duplicates and conflicting predictor labels."""
    all_columns = list(data.columns)
    predictors = [column for column in all_columns if column != CLASS_COLUMN]
    complete_group_sizes = (
        data.groupby(all_columns, dropna=False, sort=False).size()
    )
    duplicate_group_sizes = complete_group_sizes[complete_group_sizes > 1]

    conflicting_groups = sum(
        group[CLASS_COLUMN].nunique(dropna=False) > 1
        for _, group in data.groupby(predictors, dropna=False, sort=False)
    )
    duplicate_classes = set(
        data.loc[data.duplicated(keep=False), CLASS_COLUMN]
    )

    findings = {
        "raw_rows": len(data),
        "predictors": len(predictors),
        "duplicate_groups": len(duplicate_group_sizes),
        "duplicate_rows": int(duplicate_group_sizes.sum()),
        "extra_rows": int((duplicate_group_sizes - 1).sum()),
        "conflicting_profiles": int(conflicting_groups),
        "minimum_duplicate_group_size": (
            int(duplicate_group_sizes.min()) if len(duplicate_group_sizes) else 0
        ),
        "maximum_duplicate_group_size": (
            int(duplicate_group_sizes.max()) if len(duplicate_group_sizes) else 0
        ),
    }
    if duplicate_classes != {"HOROZ"}:
        raise CleaningError(
            f"Expected duplicate rows only in HOROZ, found {sorted(duplicate_classes)}."
        )
    findings["duplicate_class_matches"] = int(duplicate_classes == {"HOROZ"})
    return findings


def validate_expected(
    data: pd.DataFrame,
    clean_data: pd.DataFrame,
    findings: dict[str, int],
) -> None:
    """Compare the independent calculations with the verified expectations."""
    counts_before = data[CLASS_COLUMN].value_counts().to_dict()
    counts_after = clean_data[CLASS_COLUMN].value_counts().to_dict()
    checks = {
        "raw_rows": findings["raw_rows"] == EXPECTED_RAW_ROWS,
        "predictors": findings["predictors"] == EXPECTED_PREDICTORS,
        "duplicate_groups": (
            findings["duplicate_groups"] == EXPECTED_DUPLICATE_GROUPS
        ),
        "duplicate_rows": findings["duplicate_rows"] == EXPECTED_DUPLICATE_ROWS,
        "extra_rows": findings["extra_rows"] == EXPECTED_REMOVED_ROWS,
        "all_groups_have_two_rows": (
            findings["minimum_duplicate_group_size"] == 2
            and findings["maximum_duplicate_group_size"] == 2
        ),
        "all_duplicates_are_horoz": bool(findings["duplicate_class_matches"]),
        "no_conflicting_profiles": findings["conflicting_profiles"] == 0,
        "clean_rows": len(clean_data) == EXPECTED_CLEAN_ROWS,
        "no_complete_duplicates_after_cleaning": (
            not clean_data.duplicated(keep=False).any()
        ),
        "class_counts_before_match": (
            counts_before == EXPECTED_CLASS_COUNTS_BEFORE
        ),
        "class_counts_after_match": counts_after == EXPECTED_CLASS_COUNTS_AFTER,
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise CleaningError(
            f"Verified data expectations did not match: {failed!r}. "
            "No output was written."
        )


def build_class_report(
    data: pd.DataFrame,
    clean_data: pd.DataFrame,
) -> pd.DataFrame:
    """Build a before/after class-count and proportion table."""
    class_order = data[CLASS_COLUMN].value_counts().index
    before_counts = data[CLASS_COLUMN].value_counts().reindex(class_order)
    after_counts = clean_data[CLASS_COLUMN].value_counts().reindex(
        class_order,
        fill_value=0,
    )
    report = pd.DataFrame(
        {
            "count_before": before_counts,
            "proportion_before": before_counts / len(data),
            "count_after": after_counts,
            "proportion_after": after_counts / len(clean_data),
            "count_change": after_counts - before_counts,
        }
    )
    report.index.name = CLASS_COLUMN
    return report


def build_checks_table(findings: dict[str, int]) -> pd.DataFrame:
    """Return a small machine-readable validation table."""
    return pd.DataFrame(
        [
            {"check": "raw_rows", "value": findings["raw_rows"]},
            {"check": "predictors", "value": findings["predictors"]},
            {"check": "duplicate_groups", "value": findings["duplicate_groups"]},
            {"check": "duplicate_rows", "value": findings["duplicate_rows"]},
            {"check": "removed_extra_rows", "value": findings["extra_rows"]},
            {
                "check": "conflicting_profiles",
                "value": findings["conflicting_profiles"],
            },
            {
                "check": "all_duplicates_are_horoz",
                "value": findings["duplicate_class_matches"],
            },
        ]
    )


def run(
    workbook_path: Path,
    processed_path: Path,
    metadata_path: Path,
    report_path: Path,
    checks_path: Path,
) -> None:
    """Validate, deduplicate, and save the processed dataset."""
    data, source_sha256 = load_raw_data(workbook_path)
    findings = validate_duplicates(data)
    clean_data = data.drop_duplicates(
        subset=list(data.columns),
        keep="first",
    ).copy()
    validate_expected(data, clean_data, findings)

    if sha256_file(workbook_path) != source_sha256:
        raise CleaningError("Raw workbook changed before outputs were written.")

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    checks_path.parent.mkdir(parents=True, exist_ok=True)

    clean_data.to_csv(
        processed_path,
        index=True,
        index_label="source_row_position",
        lineterminator="\n",
    )
    class_report = build_class_report(data, clean_data)
    class_report.to_csv(report_path, float_format="%.9f")
    build_checks_table(findings).to_csv(checks_path, index=False)

    processed_sha256 = sha256_file(processed_path)
    metadata = {
        "sheet_name": SHEET_NAME,
        "source_workbook": str(workbook_path.resolve()),
        "source_sha256": source_sha256,
        "processed_data": str(processed_path.resolve()),
        "processed_sha256": processed_sha256,
        "raw_rows": len(data),
        "clean_rows": len(clean_data),
        "removed_rows": len(data) - len(clean_data),
        "duplicate_groups": findings["duplicate_groups"],
        "duplicate_rows": findings["duplicate_rows"],
        "conflicting_profiles": findings["conflicting_profiles"],
        "class_counts_before": (
            data[CLASS_COLUMN].value_counts().to_dict()
        ),
        "class_counts_after": (
            clean_data[CLASS_COLUMN].value_counts().to_dict()
        ),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if sha256_file(workbook_path) != source_sha256:
        raise CleaningError("Raw workbook changed while outputs were written.")

    print("DRY BEAN COMPLETE-ROW DEDUPLICATION")
    print(f"Raw workbook: {workbook_path.resolve()}")
    print(f"Raw SHA-256: {source_sha256}")
    print(f"Raw shape: {data.shape[0]:,} rows x {data.shape[1]:,} columns")
    print(f"Predictors: {findings['predictors']}")
    print(f"Duplicate groups: {findings['duplicate_groups']:,}")
    print(f"Rows in duplicate groups: {findings['duplicate_rows']:,}")
    print(f"Extra rows removed: {findings['extra_rows']:,}")
    print(f"Conflicting-label profiles: {findings['conflicting_profiles']:,}")
    print(f"Clean shape: {clean_data.shape[0]:,} rows x {clean_data.shape[1]:,} columns")
    print(f"Remaining complete duplicates: {int(clean_data.duplicated().sum()):,}")
    print("\nClass counts before and after:")
    print(class_report.to_string(formatters={
        "proportion_before": "{:.6f}".format,
        "proportion_after": "{:.6f}".format,
    }))
    print(f"\nProcessed data: {processed_path.resolve()}")
    print(f"Processed SHA-256: {processed_sha256}")
    print(f"Raw workbook unchanged: {sha256_file(workbook_path) == source_sha256}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Remove exact complete duplicate rows from the raw workbook."
    )
    parser.add_argument(
        "workbook",
        type=Path,
        help="Path to the raw Dry_Bean_Dataset.xlsx",
    )
    parser.add_argument(
        "--processed-data",
        type=Path,
        default=DEFAULT_PROCESSED_DATA,
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA,
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
    )
    parser.add_argument(
        "--checks",
        type=Path,
        default=DEFAULT_CHECKS,
    )
    return parser.parse_args()


def main() -> int:
    """Run deduplication and return a process exit status."""
    args = parse_args()
    try:
        run(
            args.workbook,
            args.processed_data,
            args.metadata,
            args.report,
            args.checks,
        )
    except CleaningError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
