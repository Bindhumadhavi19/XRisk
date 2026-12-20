"""
Dataset parsing, validation, task-type inference, and leakage-safe splitting.

All validation failures raise `ValidationAPIError` (HTTP 422) with clear,
non-sensitive error details.
"""

import csv
import io
import math
import random
from collections import Counter
from typing import Any

from flask import current_app, has_app_context

from app.errors.exceptions import ValidationAPIError

MIN_DATASET_ROWS = 10
MAX_CSV_ROWS = 10000
MAX_CSV_COLUMNS = 200
MAX_CSV_BYTES = 25 * 1024 * 1024
MAX_CLASSIFICATION_CLASSES = 20
MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "?"}


def _resolve_csv_limits(
    max_rows: int | None = None,
    max_columns: int | None = None,
) -> tuple[int, int]:
    rows_limit = max_rows
    cols_limit = max_columns
    if has_app_context():
        if rows_limit is None:
            rows_limit = int(current_app.config.get("MAX_CSV_ROWS", MAX_CSV_ROWS))
        if cols_limit is None:
            cols_limit = int(current_app.config.get("MAX_CSV_COLUMNS", MAX_CSV_COLUMNS))
    return (
        rows_limit if rows_limit is not None else MAX_CSV_ROWS,
        cols_limit if cols_limit is not None else MAX_CSV_COLUMNS,
    )


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in MISSING_TOKENS:
        return True
    return False


def try_parse_float(value: Any) -> float | None:
    if is_missing(value):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, str):
        try:
            val = float(value.strip())
            return val if math.isfinite(val) else None
        except ValueError:
            return None
    return None


def parse_csv_bytes(
    raw_bytes: bytes,
    filename: str = "dataset.csv",
    *,
    max_rows: int | None = None,
    max_columns: int | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Validate and parse raw CSV bytes into `(headers, rows)`."""
    if not filename or not filename.lower().endswith(".csv"):
        raise ValidationAPIError(
            "Invalid file format. Only '.csv' files are supported.",
            details={"file": "Uploaded file must have a .csv extension."},
        )

    if not raw_bytes or not raw_bytes.strip():
        raise ValidationAPIError(
            "Uploaded CSV file is empty.",
            details={"file": "CSV file contains no data."},
        )

    max_bytes = (
        int(current_app.config.get("MAX_CONTENT_LENGTH", MAX_CSV_BYTES))
        if has_app_context()
        else MAX_CSV_BYTES
    )
    if len(raw_bytes) > max_bytes:
        raise ValidationAPIError(
            "Uploaded CSV file exceeds the maximum allowed size.",
            details={"max_size_bytes": max_bytes},
        )

    if b"\x00" in raw_bytes[:4096]:
        raise ValidationAPIError(
            "Uploaded file appears to be binary rather than valid UTF-8 CSV text.",
            details={"file": "Binary content is not allowed."},
        )

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValidationAPIError(
            "Uploaded CSV file must be UTF-8 encoded.",
            details={"file": "Unable to decode file as UTF-8 text."},
        ) from None

    return parse_csv_text(text, max_rows=max_rows, max_columns=max_columns)


def parse_csv_text(
    csv_text: str,
    *,
    max_rows: int | None = None,
    max_columns: int | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Parse CSV text into `(headers, rows)` and validate structure and size bounds."""
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise ValidationAPIError(
            "CSV dataset is empty.",
            details={"dataset": "Provide non-empty CSV content."},
        )

    row_cap, col_cap = _resolve_csv_limits(max_rows=max_rows, max_columns=max_columns)

    stream = io.StringIO(csv_text.strip())
    try:
        reader = csv.reader(stream)
        raw_headers = next(reader, None)
    except csv.Error:
        raise ValidationAPIError(
            "Malformed CSV content.",
            details={"dataset": "Unable to parse CSV rows."},
        ) from None

    if not raw_headers:
        raise ValidationAPIError(
            "CSV dataset is missing a header row.",
            details={"dataset": "First row must contain column names."},
        )

    headers = [h.strip() for h in raw_headers]
    if len(headers) > col_cap:
        raise ValidationAPIError(
            f"Dataset has too many columns ({len(headers)}; maximum allowed is {col_cap}).",
            details={"column_count": len(headers), "max_columns": col_cap},
        )

    if any(not h for h in headers):
        raise ValidationAPIError(
            "CSV header contains blank column names.",
            details={"columns": "Every column in the header row must have a name."},
        )

    if len(set(headers)) != len(headers):
        raise ValidationAPIError(
            "CSV header contains duplicate column names.",
            details={"columns": "Column names must be unique."},
        )

    if len(headers) < 2:
        raise ValidationAPIError(
            "Dataset must contain at least one feature column and one target column.",
            details={"columns": f"Found only {len(headers)} column(s)."},
        )

    rows: list[dict[str, Any]] = []
    try:
        for row_idx, values in enumerate(reader, start=2):
            if not values or all(not v.strip() for v in values):
                continue
            if len(rows) >= row_cap:
                raise ValidationAPIError(
                    f"Dataset exceeds the maximum allowed row count ({row_cap}).",
                    details={"max_rows": row_cap},
                )
            if len(values) != len(headers):
                raise ValidationAPIError(
                    f"CSV row {row_idx} has {len(values)} values, expected {len(headers)}.",
                    details={"row": row_idx, "expected_columns": len(headers), "actual_columns": len(values)},
                )
            rows.append({headers[i]: values[i].strip() for i in range(len(headers))})
    except csv.Error:
        raise ValidationAPIError(
            "Malformed CSV content encountered while reading rows.",
            details={"dataset": "Invalid CSV quoting or delimiter structure."},
        ) from None

    return headers, rows


def validate_and_prepare_dataset(
    headers: list[str],
    rows: list[dict[str, Any]],
    target_column: str,
    requested_task_type: str = "auto",
) -> tuple[list[str], list[dict[str, Any]], list[Any], str]:
    """
    Validate dataset rows and target column, infer or verify the task type,
    and return `(feature_columns, clean_feature_rows, targets, task_type)`.
    """
    if not isinstance(target_column, str) or not target_column.strip():
        raise ValidationAPIError(
            "Target column name is required.",
            details={"target_column": "Specify a non-empty target_column."},
        )

    target_col = target_column.strip()
    if target_col not in headers:
        raise ValidationAPIError(
            f"Target column '{target_col}' was not found in the dataset.",
            details={"target_column": target_col, "available_columns": headers},
        )

    task_mode = (requested_task_type or "auto").strip().lower()
    if task_mode not in {"auto", "classification", "regression"}:
        raise ValidationAPIError(
            f"Unsupported task_type '{requested_task_type}'.",
            details={"task_type": "Must be 'auto', 'classification', or 'regression'."},
        )

    feature_columns = [col for col in headers if col != target_col]
    if not feature_columns:
        raise ValidationAPIError(
            "Dataset must contain at least one feature column besides the target column.",
            details={"target_column": target_col},
        )

    valid_rows: list[dict[str, Any]] = []
    raw_targets: list[Any] = []
    for row in rows:
        target_val = row.get(target_col)
        if is_missing(target_val):
            continue
        valid_rows.append({col: row.get(col) for col in feature_columns})
        raw_targets.append(target_val)

    if len(valid_rows) < MIN_DATASET_ROWS:
        raise ValidationAPIError(
            f"Insufficient data: at least {MIN_DATASET_ROWS} rows with valid '{target_col}' values are required (found {len(valid_rows)}).",
            details={"min_required_rows": MIN_DATASET_ROWS, "valid_rows": len(valid_rows)},
        )

    parsed_numeric_targets = [try_parse_float(v) for v in raw_targets]
    all_numeric = all(v is not None for v in parsed_numeric_targets)

    unique_raw = {str(v).strip() for v in raw_targets}
    if len(unique_raw) < 2:
        raise ValidationAPIError(
            f"Target column '{target_col}' has fewer than 2 distinct values and cannot be used for training.",
            details={"target_column": target_col, "unique_values_count": len(unique_raw)},
        )

    # Determine task type
    if task_mode == "regression":
        if not all_numeric:
            raise ValidationAPIError(
                f"Target column '{target_col}' contains non-numeric values and cannot be used for regression.",
                details={"target_column": target_col, "task_type": "regression"},
            )
        inferred_task = "regression"
    elif task_mode == "classification":
        inferred_task = "classification"
    else:
        if not all_numeric:
            inferred_task = "classification"
        else:
            numeric_vals = [v for v in parsed_numeric_targets if v is not None]
            all_integer_like = all(float(v).is_integer() for v in numeric_vals)
            num_unique = len(set(numeric_vals))
            unique_ratio = num_unique / len(numeric_vals)
            if all_integer_like and num_unique <= 10 and (num_unique <= 5 or unique_ratio <= 0.25):
                inferred_task = "classification"
            else:
                inferred_task = "regression"

    if inferred_task == "classification":
        normalized_targets: list[Any] = []
        for val, num_val in zip(raw_targets, parsed_numeric_targets):
            if all_numeric and num_val is not None and float(num_val).is_integer():
                normalized_targets.append(str(int(num_val)))
            else:
                normalized_targets.append(str(val).strip())

        class_counts = Counter(normalized_targets)
        if len(class_counts) > MAX_CLASSIFICATION_CLASSES:
            raise ValidationAPIError(
                f"Target column '{target_col}' has too many distinct classes ({len(class_counts)}) for classification.",
                details={
                    "target_column": target_col,
                    "distinct_classes": len(class_counts),
                    "max_supported_classes": MAX_CLASSIFICATION_CLASSES,
                },
            )
        rare_classes = [cls for cls, count in class_counts.items() if count < 2]
        if rare_classes:
            raise ValidationAPIError(
                f"Target column '{target_col}' contains classes with fewer than 2 samples, preventing reliable train/test splitting.",
                details={"target_column": target_col, "underrepresented_classes": rare_classes[:10]},
            )
        return feature_columns, valid_rows, normalized_targets, "classification"

    # Regression targets
    regression_targets = [float(v) for v in parsed_numeric_targets if v is not None]
    return feature_columns, valid_rows, regression_targets, "regression"


def split_train_test(
    feature_rows: list[dict[str, Any]],
    targets: list[Any],
    task_type: str,
    test_size: float = 0.2,
    random_seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Any], list[Any], list[int], list[int]]:
    """
    Split dataset into training and testing sets BEFORE preprocessing.

    Uses stratified splitting for classification so every class is present
    in both train and test sets, and seeded randomized splitting for regression.
    """
    if not (0.1 <= test_size <= 0.5):
        raise ValidationAPIError(
            "test_size must be between 0.1 and 0.5.",
            details={"test_size": test_size},
        )

    n_samples = len(feature_rows)
    rng = random.Random(random_seed)

    if task_type == "classification":
        indices_by_class: dict[Any, list[int]] = {}
        for idx, label in enumerate(targets):
            indices_by_class.setdefault(label, []).append(idx)

        train_indices: list[int] = []
        test_indices: list[int] = []
        for label in sorted(indices_by_class.keys(), key=str):
            cls_indices = list(indices_by_class[label])
            rng.shuffle(cls_indices)
            n_cls_test = max(1, min(len(cls_indices) - 1, round(len(cls_indices) * test_size)))
            test_indices.extend(cls_indices[:n_cls_test])
            train_indices.extend(cls_indices[n_cls_test:])

        rng.shuffle(train_indices)
        rng.shuffle(test_indices)
    else:
        all_indices = list(range(n_samples))
        rng.shuffle(all_indices)
        n_test = max(2, min(n_samples - 2, round(n_samples * test_size)))
        test_indices = all_indices[:n_test]
        train_indices = all_indices[n_test:]

    x_train = [feature_rows[i] for i in train_indices]
    x_test = [feature_rows[i] for i in test_indices]
    y_train = [targets[i] for i in train_indices]
    y_test = [targets[i] for i in test_indices]

    return x_train, x_test, y_train, y_test, train_indices, test_indices
