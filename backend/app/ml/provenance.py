"""
Provenance, dataset fingerprinting, and reproducibility metadata helpers for XRisk.

Computes deterministic SHA-256 dataset content fingerprints, split fingerprints,
preprocessing configuration snapshots, estimator hyperparameter records, and runtime
library versions without persisting raw feature values or sensitive input records.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib.metadata
import json
import platform
from typing import Any

from app.ml.preprocessing import TabularPreprocessor

_TRACKED_PACKAGES: tuple[str, ...] = (
    "Flask",
    "pymongo",
    "numpy",
    "scipy",
    "scikit-learn",
    "shap",
    "lime",
)


def compute_dataset_sha256(
    *,
    csv_bytes: bytes | None = None,
    csv_text: str | None = None,
) -> str | None:
    """
    Compute a deterministic SHA-256 hex digest for CSV dataset content.

    Normalizes UTF-8 BOM and line endings (`\\r\\n` / `\\r` -> `\\n`) so identical
    CSV content produces identical hashes across file upload and text/library modes.
    """
    if csv_text is not None:
        normalized = csv_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    if csv_bytes is not None:
        try:
            decoded = csv_bytes.decode("utf-8-sig")
            normalized = decoded.replace("\r\n", "\n").replace("\r", "\n").strip()
            return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        except UnicodeDecodeError:
            return hashlib.sha256(csv_bytes).hexdigest()

    return None


def compute_split_fingerprint(
    *,
    train_indices: list[int],
    test_indices: list[int],
    feature_columns: list[str],
    random_seed: int,
) -> str:
    """Compute deterministic 12-char SHA-256 digest of exact split indices and columns."""
    payload = {
        "train": [int(i) for i in train_indices],
        "test": [int(i) for i in test_indices],
        "cols": list(feature_columns),
        "seed": int(random_seed),
    }
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


@lru_cache(maxsize=1)
def collect_library_versions() -> dict[str, str]:
    """Collect installed runtime and ML dependency versions safely."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg_name in _TRACKED_PACKAGES:
        try:
            versions[pkg_name.lower()] = importlib.metadata.version(pkg_name)
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    return versions


def _canonical_model_type(model: Any, requested_model_type: str | None = None) -> str:
    req = (requested_model_type or "").strip().lower()
    if req:
        return req
    raw_name = str(getattr(model, "model_name", "") or "").strip().lower()
    if raw_name == "l2_logistic_regression":
        return "logistic_regression"
    if raw_name == "ridge_linear_regression":
        return "ridge_regression"
    if "random_forest" in raw_name:
        return "random_forest"
    if "gradient_boosting" in raw_name:
        return "gradient_boosting"
    return raw_name or "unknown"


def extract_model_provenance(
    model: Any,
    *,
    requested_model_type: str | None = None,
) -> dict[str, Any]:
    """Extract non-sensitive estimator identity and configured hyperparameters."""
    model_name = str(getattr(model, "model_name", "Unknown_Estimator"))
    model_family = str(getattr(model, "model_family", "linear"))
    model_type = _canonical_model_type(model, requested_model_type=requested_model_type)

    hyperparams: dict[str, Any] = {}
    for attr in (
        "learning_rate",
        "max_iter",
        "l2_penalty",
        "n_estimators",
        "max_depth",
        "min_samples_leaf",
        "max_features",
        "subsample",
        "random_state",
        "n_jobs",
    ):
        if hasattr(model, attr):
            val = getattr(model, attr)
            if isinstance(val, (int, float, bool, str)) or val is None:
                hyperparams[attr] = val

    return {
        "model_type": model_type,
        "model_name": model_name,
        "model_family": model_family,
        "hyperparameters": hyperparams,
    }


def build_preprocessing_provenance(preprocessor: TabularPreprocessor) -> dict[str, Any]:
    """
    Build sanitized preprocessing schema and configuration metadata without
    persisting raw sample values, medians, means, or category tokens.
    """
    summary = preprocessor.summary()
    return {
        "fitted_on": summary.get("fitted_on", "train_split_only"),
        "fitted_train_rows": int(summary.get("fitted_train_rows", 0)),
        "max_categories": int(getattr(preprocessor, "max_categories", 20)),
        "numerical_feature_count": len(summary.get("numerical_features") or []),
        "categorical_feature_count": len(summary.get("categorical_features") or []),
        "dropped_feature_count": len(summary.get("dropped_features") or []),
        "encoded_feature_count": int(summary.get("encoded_feature_count", 0)),
        "numerical_features": list(summary.get("numerical_features") or []),
        "categorical_features": list(summary.get("categorical_features") or []),
        "dropped_features": list(summary.get("dropped_features") or []),
    }


def build_prediction_provenance(
    *,
    dataset_sha256: str | None,
    random_seed: int,
    test_size: float,
    split_fingerprint: str,
    task_type: str,
    train_rows: int,
    test_rows: int,
    total_valid_rows: int,
    preprocessor: TabularPreprocessor,
    model: Any,
    requested_model_type: str | None = None,
) -> dict[str, Any]:
    """Assemble compact provenance metadata for a single prediction run."""
    split_strategy = (
        "stratified_holdout"
        if task_type == "classification"
        else "seeded_random_holdout"
    )
    return {
        "schema_version": "1.0",
        "dataset_sha256": dataset_sha256,
        "random_seed": int(random_seed),
        "split_config": {
            "strategy": split_strategy,
            "test_size": float(test_size),
            "random_seed": int(random_seed),
            "split_fingerprint": split_fingerprint,
            "train_rows": int(train_rows),
            "test_rows": int(test_rows),
            "total_valid_rows": int(total_valid_rows),
        },
        "preprocessing": build_preprocessing_provenance(preprocessor),
        "model": extract_model_provenance(
            model, requested_model_type=requested_model_type
        ),
        "library_versions": collect_library_versions(),
    }


def build_benchmark_provenance(
    *,
    dataset_sha256: str | None,
    random_seed: int,
    test_size: float,
    split_fingerprint: str,
    task_type: str,
    train_rows: int,
    test_rows: int,
    total_valid_rows: int,
    validation_config: dict[str, Any],
    preprocessor: TabularPreprocessor,
    candidate_models_provenance: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble compact provenance metadata for a multi-model benchmark run."""
    return {
        "schema_version": "1.0",
        "dataset_sha256": dataset_sha256,
        "random_seed": int(random_seed),
        "split_config": {
            "strategy": (
                "stratified_holdout"
                if task_type == "classification"
                else "seeded_random_holdout"
            ),
            "test_size": float(test_size),
            "random_seed": int(random_seed),
            "split_fingerprint": split_fingerprint,
            "train_rows": int(train_rows),
            "test_rows": int(test_rows),
            "total_valid_rows": int(total_valid_rows),
            "cv_strategy": validation_config.get("cv_strategy"),
            "requested_cv_folds": validation_config.get("requested_cv_folds"),
            "effective_cv_folds": validation_config.get("effective_cv_folds"),
            "preprocessor_scope": validation_config.get("preprocessor_scope"),
        },
        "preprocessing": build_preprocessing_provenance(preprocessor),
        "models": list(candidate_models_provenance),
        "library_versions": collect_library_versions(),
    }
