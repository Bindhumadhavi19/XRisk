"""
Reusable tabular feature preprocessing pipeline.

`TabularPreprocessor` MUST be fitted exclusively on the training split
(`fit(x_train, feature_columns)`) and then applied via `transform(...)`
to training, test, and new inference rows to prevent data leakage.
"""

from collections import Counter
import math
import statistics
from typing import Any

from app.errors.exceptions import ValidationAPIError
from app.ml.dataset import is_missing, try_parse_float

MAX_ONE_HOT_CATEGORIES = 20


class TabularPreprocessor:
    """
    Fits numerical imputation/scaling and categorical imputation/one-hot
    encoding on training rows only.
    """

    def __init__(self, max_categories: int = MAX_ONE_HOT_CATEGORIES) -> None:
        self.max_categories = max_categories
        self.is_fitted: bool = False
        self.fitted_train_row_count: int = 0
        self.numerical_features: list[str] = []
        self.categorical_features: list[str] = []
        self.dropped_features: list[str] = []
        self.encoded_feature_names: list[str] = []
        self.encoded_to_source_feature: list[str] = []

        self._num_stats: dict[str, dict[str, float]] = {}
        self._cat_stats: dict[str, dict[str, Any]] = {}

    def fit(
        self, x_train: list[dict[str, Any]], feature_columns: list[str]
    ) -> "TabularPreprocessor":
        if not x_train:
            raise ValidationAPIError(
                "Cannot fit preprocessor on an empty training set.",
                details={"x_train": "Training split contains 0 rows."},
            )

        self.numerical_features = []
        self.categorical_features = []
        self.dropped_features = []
        self.encoded_feature_names = []
        self.encoded_to_source_feature = []
        self._num_stats = {}
        self._cat_stats = {}

        for col in feature_columns:
            non_missing_raw = [
                row.get(col) for row in x_train if not is_missing(row.get(col))
            ]
            if not non_missing_raw:
                self.dropped_features.append(col)
                continue

            parsed_floats = [try_parse_float(v) for v in non_missing_raw]
            numeric_count = sum(1 for v in parsed_floats if v is not None)

            if numeric_count / len(non_missing_raw) >= 0.8:
                clean_nums = [float(v) for v in parsed_floats if v is not None]
                if len(set(clean_nums)) <= 1:
                    self.dropped_features.append(col)
                    continue

                median_val = float(statistics.median(clean_nums))
                imputed_col = [
                     (
                        float(try_parse_float(row.get(col)))  # type: ignore[arg-type]
                        if try_parse_float(row.get(col)) is not None
                        else median_val
                    )
                    for row in x_train
                ]
                mean_val = float(statistics.fmean(imputed_col))
                variance = sum((x - mean_val) ** 2 for x in imputed_col) / max(
                    1, len(imputed_col)
                )
                std_val = math.sqrt(variance)
                if std_val < 1e-12:
                    self.dropped_features.append(col)
                    continue

                self.numerical_features.append(col)
                self._num_stats[col] = {
                    "median": median_val,
                    "mean": mean_val,
                    "std": std_val,
                }
                self.encoded_feature_names.append(col)
                self.encoded_to_source_feature.append(col)
            else:
                clean_strs = [str(v).strip() for v in non_missing_raw if str(v).strip()]
                counts = Counter(clean_strs)
                if len(counts) <= 1:
                    self.dropped_features.append(col)
                    continue

                # Avoid treating high-cardinality unique row IDs on training rows as one-hot features
                if len(counts) == len(x_train) and len(x_train) >= 8:
                    self.dropped_features.append(col)
                    continue

                mode_val = counts.most_common(1)[0][0]
                top_categories = [
                    cat for cat, _ in counts.most_common(self.max_categories)
                ]

                self.categorical_features.append(col)
                self._cat_stats[col] = {
                    "mode": mode_val,
                    "categories": top_categories,
                }
                for cat in top_categories:
                    self.encoded_feature_names.append(f"{col}={cat}")
                    self.encoded_to_source_feature.append(col)

        if not self.encoded_feature_names:
            raise ValidationAPIError(
                "No usable feature columns remain after removing empty, constant, or identifier-only columns.",
                details={"dropped_features": self.dropped_features},
            )

        self.fitted_train_row_count = len(x_train)
        self.is_fitted = True
        return self

    def transform(self, rows: list[dict[str, Any]]) -> list[list[float]]:
        if not self.is_fitted:
            raise RuntimeError("TabularPreprocessor must be fitted before calling transform().")

        matrix: list[list[float]] = []
        for row in rows:
            vec: list[float] = []
            for col in self.numerical_features:
                stats = self._num_stats[col]
                parsed = try_parse_float(row.get(col))
                val = float(parsed) if parsed is not None else stats["median"]
                standardized = (val - stats["mean"]) / stats["std"]
                vec.append(standardized)

            for col in self.categorical_features:
                cat_info = self._cat_stats[col]
                raw_val = row.get(col)
                val_str = (
                    cat_info["mode"]
                    if is_missing(raw_val)
                    else str(raw_val).strip()
                )
                for cat in cat_info["categories"]:
                    vec.append(1.0 if val_str == cat else 0.0)

            matrix.append(vec)
        return matrix

    def fit_transform(
        self, x_train: list[dict[str, Any]], feature_columns: list[str]
    ) -> list[list[float]]:
        self.fit(x_train, feature_columns)
        return self.transform(x_train)

    def summary(self) -> dict[str, Any]:
        return {
            "fitted_on": "train_split_only",
            "fitted_train_rows": self.fitted_train_row_count,
            "numerical_features": list(self.numerical_features),
            "categorical_features": list(self.categorical_features),
            "dropped_features": list(self.dropped_features),
            "encoded_feature_count": len(self.encoded_feature_names),
        }
