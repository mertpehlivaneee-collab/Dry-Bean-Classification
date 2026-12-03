#!/usr/bin/env python3
"""Create a deterministic grouped train/test split from cleaned data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


CLASS_COLUMN = "Class"
EXPECTED_PREDICTORS = 16
EXPECTED_CLEAN_ROWS = 13_543
N_SPLITS = 5
RANDOM_STATE = 42
DEFAULT_PROCESSED_DATA = Path("data/processed/dry_bean_clean.csv")
DEFAULT_METADATA = Path("data/processed/dry_bean_clean_metadata.json")
DEFAULT_OUTPUT = Path("results/split_assignments.csv")


class SplitError(Exception):
    """An expected split error that should be shown without a traceback."""


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_processed_data(
    workbook_path: Path,
    processed_path: Path,
    metadata_path: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load cleaned data and verify its provenance against the raw workbook."""
    for path, description in (
        (workbook_path, "Raw workbook"),
        (processed_path, "Processed data"),
        (metadata_path, "Cleaning metadata"),
    ):
        if not path.exists():
            raise SplitError(f"{description} not found: {path}")
        if not path.is_file():
            raise SplitError(f"{description} path is not a file: {path}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SplitError(f"Could not read cleaning metadata: {exc}") from exc

    source_sha256 = sha256_file(workbook_path)
    processed_hash_before = sha256_file(processed_path)
    if source_sha256 != metadata.get("source_sha256"):
        raise SplitError("Processed data metadata does not match the raw workbook.")
    if processed_hash_before != metadata.get("processed_sha256"):
        raise SplitError("Processed data hash does not match its metadata.")

    try:
        data = pd.read_csv(
            processed_path,
            index_col="source_row_position",
        )
    except (OSError, ValueError) as exc:
        raise SplitError(f"Could not read processed data: {exc}") from exc

    if sha256_file(processed_path) != processed_hash_before:
        raise SplitError("Processed data changed while it was being read.")
    if sha256_file(workbook_path) != source_sha256:
        raise SplitError("Raw workbook changed while processed data was read.")
    if CLASS_COLUMN not in data.columns:
        raise SplitError(f"Required column '{CLASS_COLUMN}' is missing.")

    predictors = [column for column in data.columns if column != CLASS_COLUMN]
    if len(predictors) != EXPECTED_PREDICTORS:
        raise SplitError(
            f"Expected {EXPECTED_PREDICTORS} predictors, found {len(predictors)}."
        )
    if len(data) != EXPECTED_CLEAN_ROWS:
        raise SplitError(
            f"Expected {EXPECTED_CLEAN_ROWS:,} cleaned rows, found {len(data):,}."
        )
    if data.index.has_duplicates:
        raise SplitError("Processed source row positions are not unique.")
    if data[CLASS_COLUMN].isna().any():
        raise SplitError(f"Column '{CLASS_COLUMN}' contains missing labels.")
    if data.duplicated(keep=False).any():
        raise SplitError("Processed data still contains complete duplicate rows.")

    metadata["_processed_sha256_loaded"] = processed_hash_before
    return data, metadata


def create_assignments(
    data: pd.DataFrame,
    source_sha256: str,
) -> tuple[pd.DataFrame, int]:
    """Assign the first reproducible StratifiedGroupKFold partition to rows."""
    predictors = [column for column in data.columns if column != CLASS_COLUMN]
    group_numbers = (
        data.groupby(predictors, sort=False, dropna=False)
        .ngroup()
        .to_numpy()
    )
    group_ids = np.array(
        [f"group_{group_number:05d}" for group_number in group_numbers]
    )

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    train_row_numbers, test_row_numbers = next(
        splitter.split(
            data[predictors],
            data[CLASS_COLUMN],
            groups=group_numbers,
        )
    )

    partitions = np.full(len(data), "", dtype=object)
    partitions[train_row_numbers] = "train"
    partitions[test_row_numbers] = "test"
    assignments = pd.DataFrame(
        {
            "row_position": data.index.to_numpy(dtype=np.int64),
            "partition": partitions,
            "group_id": group_ids,
            "source_sha256": source_sha256,
        }
    )
    return assignments, int(pd.Series(group_numbers).nunique())


def verify_assignments(
    data: pd.DataFrame,
    assignments: pd.DataFrame,
    source_sha256: str,
) -> dict[str, object]:
    """Validate coverage, overlap, grouping, and class representation."""
    expected_positions = set(data.index.astype(int))
    assigned_positions = set(assignments["row_position"].astype(int))
    train_positions = set(
        assignments.loc[assignments["partition"] == "train", "row_position"]
    )
    test_positions = set(
        assignments.loc[assignments["partition"] == "test", "row_position"]
    )
    overlap = train_positions.intersection(test_positions)
    group_partition_counts = assignments.groupby("group_id")["partition"].nunique()
    crossing_groups = int(group_partition_counts.gt(1).sum())
    recorded_hashes = set(assignments["source_sha256"])
    all_classes = set(data[CLASS_COLUMN])
    class_sets = {
        partition: set(
            data.loc[
                assignments.loc[
                    assignments["partition"] == partition,
                    "row_position",
                ],
                CLASS_COLUMN,
            ]
        )
        for partition in ("train", "test")
    }

    checks = {
        "every_row_once": (
            len(assignments) == len(data)
            and len(assigned_positions) == len(data)
            and assigned_positions == expected_positions
        ),
        "no_overlap": len(overlap) == 0,
        "no_group_leakage": crossing_groups == 0,
        "all_classes_in_both": all(
            class_set == all_classes for class_set in class_sets.values()
        ),
        "source_hash_matches": recorded_hashes == {source_sha256},
        "valid_partitions": set(assignments["partition"]) == {"train", "test"},
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise SplitError(f"Split verification failed: {failed!r}")

    return {
        "checks": checks,
        "overlap_count": len(overlap),
        "crossing_groups": crossing_groups,
    }


def class_summary(data: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    """Return class counts and within-partition proportions."""
    joined = assignments.merge(
        data[[CLASS_COLUMN]].rename_axis("row_position").reset_index(),
        on="row_position",
        how="left",
        validate="one_to_one",
    )
    if joined[CLASS_COLUMN].isna().any():
        raise SplitError("Row positions could not be matched to class labels.")

    class_order = data[CLASS_COLUMN].value_counts().index
    counts = (
        joined.groupby(["partition", CLASS_COLUMN], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=["train", "test"], columns=class_order, fill_value=0)
    )
    totals = counts.sum(axis=1)
    proportions = counts.div(totals, axis=0)

    summary = counts.stack().rename("count").to_frame()
    summary["proportion"] = proportions.stack()
    summary.index.names = ["partition", CLASS_COLUMN]
    return summary


def write_assignments(assignments: pd.DataFrame, output_path: Path) -> None:
    """Write stable assignments with deterministic line endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(
        output_path,
        index=False,
        lineterminator="\n",
    )


def run(
    workbook_path: Path,
    processed_path: Path,
    metadata_path: Path,
    output_path: Path,
) -> None:
    """Build, validate, and save the fixed cleaned-data split assignments."""
    data, metadata = load_processed_data(
        workbook_path,
        processed_path,
        metadata_path,
    )
    source_sha256 = str(metadata["source_sha256"])
    assignments, group_count = create_assignments(data, source_sha256)
    verification = verify_assignments(data, assignments, source_sha256)
    summary = class_summary(data, assignments)
    write_assignments(assignments, output_path)

    partition_counts = assignments["partition"].value_counts()
    print("DRY BEAN GROUPED TRAIN/TEST SPLIT FROM CLEANED DATA")
    print(f"Raw workbook SHA-256: {source_sha256}")
    print(f"Processed data: {processed_path.resolve()}")
    print(f"Processed SHA-256: {metadata['_processed_sha256_loaded']}")
    print(f"Dataset: {len(data):,} rows x {data.shape[1]:,} columns")
    print(f"Predictors: {data.shape[1] - 1} (exact-match grouping)")
    print(f"Unique predictor groups: {group_count:,}")
    print(
        f"Splitter: StratifiedGroupKFold(n_splits={N_SPLITS}, "
        f"shuffle=True, random_state={RANDOM_STATE})"
    )
    print("Partition source: first yielded partition (no performance selection)")
    print()
    print(
        "Every cleaned source row appears once: "
        f"{verification['checks']['every_row_once']}"
    )
    print(f"Train/test position overlap: {verification['overlap_count']:,}")
    print(f"Groups crossing partitions: {verification['crossing_groups']:,}")
    print(
        "All seven classes in both partitions: "
        f"{verification['checks']['all_classes_in_both']}"
    )
    print(
        f"Partition row counts: train={partition_counts['train']:,}, "
        f"test={partition_counts['test']:,}"
    )
    print("\nClass counts and partition proportions:")
    print(summary.to_string(formatters={"proportion": "{:.6f}".format}))
    print(f"\nAssignments written to: {output_path.resolve()}")
    print(f"Assignments SHA-256: {sha256_file(output_path)}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Create a reproducible split from the cleaned dataset."
    )
    parser.add_argument(
        "workbook",
        type=Path,
        help="Path to the raw workbook used for provenance verification",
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
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    return parser.parse_args()


def main() -> int:
    """Run split preparation and return a process exit status."""
    args = parse_args()
    try:
        run(
            args.workbook,
            args.processed_data,
            args.metadata,
            args.output,
        )
    except SplitError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
