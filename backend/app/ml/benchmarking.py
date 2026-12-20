"""
Fair, reproducible ML benchmarking engine for XRisk.

Compares candidate models under identical data splits and strict leakage isolation:
- Classification: L2 Logistic Regression vs RandomForestClassifier vs GradientBoostingClassifier
- Regression: Ridge Regression vs RandomForestRegressor vs GradientBoostingRegressor

Design guarantees:
1. Frozen single holdout split + train-only `TabularPreprocessor` shared verbatim across candidates.
2. Deterministic Stratified K-Fold (classification) and K-Fold (regression) cross-validation
   where `TabularPreprocessor` is freshly fitted inside every training fold only.
3. No SHAP or LIME execution during benchmarking (keeps compute bounded).
4. Per-candidate failure isolation and wall-clock execution guardrails.
5. Explicit small-sample reliability flags and strict classification/regression metric separation.
"""

from __future__ import annotations

from collections import Counter
import math
import random
import statistics
import time
from typing import Any

from app.errors.exceptions import ValidationAPIError
from app.ml.dataset import (
    parse_csv_bytes,
    parse_csv_text,
    split_train_test,
    validate_and_prepare_dataset,
)
from app.ml.evaluation import evaluate_classification, evaluate_regression
from app.ml.models import create_model
from app.ml.preprocessing import TabularPreprocessor
from app.ml.provenance import (
    build_benchmark_provenance,
    compute_dataset_sha256,
    compute_split_fingerprint,
    extract_model_provenance,
)
from app.ml.risk_mapping import resolve_positive_risk_class

CLASSIFICATION_CANDIDATES: tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
)
REGRESSION_CANDIDATES: tuple[str, ...] = (
    "ridge_regression",
    "random_forest",
    "gradient_boosting",
)

DEFAULT_CV_FOLDS = 5
MIN_CV_FOLDS = 2
MAX_CV_FOLDS = 5
SMALL_DATASET_ROW_THRESHOLD = 50
LARGE_DATASET_CV_CAP_ROWS = 3000
DEFAULT_MAX_EXECUTION_SECONDS = 30.0


def _mean_and_std(values: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    mean_val = statistics.fmean(clean)
    std_val = statistics.stdev(clean) if len(clean) >= 2 else 0.0
    return {
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "n": len(clean),
    }


def _summarize_target_distribution(
    targets: list[Any], task_type: str
) -> dict[str, Any]:
    if task_type == "classification":
        counts = Counter(str(y) for y in targets)
        sorted_counts = {k: counts[k] for k in sorted(counts.keys())}
        min_cnt = min(counts.values()) if counts else 0
        max_cnt = max(counts.values()) if counts else 0
        return {
            "class_counts": sorted_counts,
            "num_classes": len(sorted_counts),
            "min_class_count": min_cnt,
            "max_class_count": max_cnt,
            "imbalance_ratio": round(max_cnt / max(1, min_cnt), 2),
        }

    nums = [float(y) for y in targets]
    if not nums:
        return {}
    return {
        "min": round(min(nums), 4),
        "max": round(max(nums), 4),
        "mean": round(statistics.fmean(nums), 4),
        "std": round(statistics.stdev(nums) if len(nums) >= 2 else 0.0, 4),
        "median": round(statistics.median(nums), 4),
    }


def generate_cv_splits(
    *,
    targets: list[Any],
    task_type: str,
    requested_folds: int = DEFAULT_CV_FOLDS,
    random_seed: int = 42,
) -> tuple[list[tuple[list[int], list[int]]], dict[str, Any]]:
    """
    Create deterministic cross-validation fold index pairs.

    Uses Stratified K-Fold for classification and K-Fold for regression.
    Adapts fold count cleanly when small sample sizes or large-row caps apply,
    returning explicit reliability metadata when sample count is small.
    """
    n_samples = len(targets)
    if requested_folds < MIN_CV_FOLDS or requested_folds > MAX_CV_FOLDS:
        raise ValidationAPIError(
            f"cv_folds must be between {MIN_CV_FOLDS} and {MAX_CV_FOLDS}.",
            details={"cv_folds": requested_folds},
        )

    cap_reason: str | None = None
    effective_folds = int(requested_folds)

    if n_samples > LARGE_DATASET_CV_CAP_ROWS and effective_folds > 3:
        effective_folds = 3
        cap_reason = (
            f"Capped cv_folds to 3 because dataset has {n_samples} rows "
            f"(> {LARGE_DATASET_CV_CAP_ROWS} guardrail)."
        )

    rng = random.Random(random_seed)

    if task_type == "classification":
        by_class: dict[str, list[int]] = {}
        for idx, label in enumerate(targets):
            by_class.setdefault(str(label), []).append(idx)

        min_class_count = min(len(v) for v in by_class.values()) if by_class else 0
        if min_class_count < MIN_CV_FOLDS:
            return [], {
                "cv_strategy": "stratified_k_fold",
                "requested_cv_folds": requested_folds,
                "effective_cv_folds": 0,
                "cv_enabled": False,
                "small_sample_cv_warning": True,
                "cv_reliability_note": (
                    f"Minority class has {min_class_count} sample(s); at least 2 are required for stratified K-Fold."
                ),
                "cv_cap_reason": cap_reason,
            }

        if effective_folds > min_class_count:
            effective_folds = min_class_count
            cap_reason = (
                f"Reduced cv_folds to {effective_folds} to match minimum class count ({min_class_count})."
            )

        buckets: list[list[int]] = [[] for _ in range(effective_folds)]
        for cls_label in sorted(by_class.keys()):
            cls_indices = list(by_class[cls_label])
            rng.shuffle(cls_indices)
            for pos, sample_idx in enumerate(cls_indices):
                buckets[pos % effective_folds].append(sample_idx)
        strategy = "stratified_k_fold"
    else:
        max_reg_folds = max(2, n_samples // 4) if n_samples >= 8 else max(1, n_samples // 2)
        if max_reg_folds < MIN_CV_FOLDS:
            return [], {
                "cv_strategy": "k_fold",
                "requested_cv_folds": requested_folds,
                "effective_cv_folds": 0,
                "cv_enabled": False,
                "small_sample_cv_warning": True,
                "cv_reliability_note": (
                    f"Dataset has only {n_samples} rows; too few for reliable K-Fold regression CV."
                ),
                "cv_cap_reason": cap_reason,
            }

        if effective_folds > max_reg_folds:
            effective_folds = max_reg_folds
            cap_reason = (
                f"Reduced cv_folds to {effective_folds} so each regression fold retains >= 4 test rows where possible."
            )

        all_indices = list(range(n_samples))
        rng.shuffle(all_indices)
        buckets = [[] for _ in range(effective_folds)]
        for pos, sample_idx in enumerate(all_indices):
            buckets[pos % effective_folds].append(sample_idx)
        strategy = "k_fold"

    folds: list[tuple[list[int], list[int]]] = []
    for k in range(effective_folds):
        test_idx = sorted(buckets[k])
        train_idx = [i for j in range(effective_folds) if j != k for i in buckets[j]]
        rng.shuffle(train_idx)
        folds.append((train_idx, test_idx))

    min_fold_test = min(len(te) for _, te in folds)
    small_sample_warning = (
        n_samples < SMALL_DATASET_ROW_THRESHOLD
        or min_fold_test < 5
        or (
            task_type == "classification"
            and min(Counter(str(y) for y in targets).values()) < 10
        )
    )
    reliability_note = (
        f"Small-sample notice: {n_samples} total rows yields ~{min_fold_test} test row(s) per fold; "
        "CV scores exhibit discrete step variance and should not be treated as statistically decisive."
        if small_sample_warning
        else f"Evaluated across {effective_folds} balanced folds (~{min_fold_test}+ test rows per fold)."
    )

    return folds, {
        "cv_strategy": strategy,
        "requested_cv_folds": requested_folds,
        "effective_cv_folds": effective_folds,
        "cv_enabled": True,
        "min_fold_test_rows": min_fold_test,
        "small_sample_cv_warning": small_sample_warning,
        "cv_reliability_note": reliability_note,
        "cv_cap_reason": cap_reason,
    }


def _evaluate_candidate_split(
    *,
    model: Any,
    task_type: str,
    x_train: list[list[float]],
    y_train: list[Any],
    x_test: list[list[float]],
    y_test: list[Any],
    positive_class: str | None,
) -> tuple[dict[str, Any], float, float]:
    t0 = time.perf_counter()
    if task_type == "classification":
        model.fit(x_train, y_train)
        train_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        t1 = time.perf_counter()
        y_pred = model.predict(x_test)
        y_proba = model.predict_proba(x_test)
        infer_ms = round((time.perf_counter() - t1) * 1000.0, 3)

        pos_cls = (
            positive_class
            if (positive_class and positive_class in getattr(model, "classes_", []))
            else resolve_positive_risk_class(list(getattr(model, "classes_", [])))
        )
        metrics = evaluate_classification(y_test, y_pred, y_proba, positive_class=pos_cls)
        return metrics, train_ms, infer_ms

    y_train_num = [float(y) for y in y_train]
    y_test_num = [float(y) for y in y_test]
    model.fit(x_train, y_train_num)
    train_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    t1 = time.perf_counter()
    y_pred_reg = model.predict(x_test)
    infer_ms = round((time.perf_counter() - t1) * 1000.0, 3)

    metrics = evaluate_regression(y_test_num, y_pred_reg)
    return metrics, train_ms, infer_ms


def _build_comparison_summary(
    *,
    task_type: str,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize top observed candidates per metric without altering default model policy."""
    ok_candidates = [c for c in candidates if c.get("status") == "ok"]
    if not ok_candidates:
        return {"completed_candidates": 0, "best_by_metric": {}}

    metric_specs = (
        [
            ("f1_macro", True),
            ("accuracy", True),
            ("roc_auc", True),
            ("brier_score", False),
        ]
        if task_type == "classification"
        else [
            ("r2", True),
            ("rmse", False),
            ("mae", False),
            ("explained_variance", True),
        ]
    )

    def _score_of(cand: dict[str, Any], metric_key: str) -> tuple[float | None, str]:
        cv_m = (cand.get("cv_metrics") or {}).get(metric_key)
        if isinstance(cv_m, dict) and cv_m.get("mean") is not None:
            return float(cv_m["mean"]), "cv_mean"
        ho_m = (cand.get("holdout_metrics") or {}).get(metric_key)
        if ho_m is not None:
            return float(ho_m), "holdout"
        return None, "unavailable"

    best_by_metric: dict[str, Any] = {}
    for metric_key, higher_is_better in metric_specs:
        scored = []
        source_used = "holdout"
        for cand in ok_candidates:
            val, src = _score_of(cand, metric_key)
            if val is not None:
                source_used = src
                scored.append((cand["model_name"], val))
        if scored:
            winner_name, winner_val = (
                max(scored, key=lambda kv: kv[1])
                if higher_is_better
                else min(scored, key=lambda kv: kv[1])
            )
            best_by_metric[metric_key] = {
                "model_name": winner_name,
                "value": round(winner_val, 4),
                "source": source_used,
            }

    return {
        "completed_candidates": len(ok_candidates),
        "best_by_metric": best_by_metric,
        "policy_note": (
            "Benchmark metrics reflect empirical performance under identical splits and "
            "preprocessing. Production prediction defaults remain unchanged until explicitly configured."
        ),
    }


def run_model_benchmark(
    *,
    target_column: str,
    csv_bytes: bytes | None = None,
    csv_text: str | None = None,
    filename: str = "dataset.csv",
    task_type: str = "auto",
    test_size: float = 0.2,
    random_seed: int = 42,
    cv_folds: int = DEFAULT_CV_FOLDS,
    candidate_models: list[str] | None = None,
    enable_cv: bool = True,
    max_execution_seconds: float = DEFAULT_MAX_EXECUTION_SECONDS,
) -> dict[str, Any]:
    """
    Benchmark baseline linear and bounded tree models fairly on identical data splits.

    SHAP and LIME are intentionally skipped per candidate to keep latency controlled.
    """
    bench_start = time.perf_counter()
    if csv_bytes is not None:
        headers, rows = parse_csv_bytes(csv_bytes, filename=filename)
    elif csv_text is not None:
        headers, rows = parse_csv_text(csv_text)
    else:
        raise ValidationAPIError(
            "A CSV dataset file or csv_text payload is required for benchmarking.",
            details={"dataset": "Provide dataset_id, file, or csv_text."},
        )

    dataset_sha256 = compute_dataset_sha256(csv_bytes=csv_bytes, csv_text=csv_text)

    feature_columns, valid_rows, targets, resolved_task_type = (
        validate_and_prepare_dataset(
            headers=headers,
            rows=rows,
            target_column=target_column,
            requested_task_type=task_type,
        )
    )

    default_candidates = (
        list(CLASSIFICATION_CANDIDATES)
        if resolved_task_type == "classification"
        else list(REGRESSION_CANDIDATES)
    )
    selected_models = (
        [str(m).strip() for m in candidate_models if str(m).strip()]
        if candidate_models
        else default_candidates
    )
    if not selected_models:
        raise ValidationAPIError(
            "candidate_models cannot be empty.",
            details={"candidate_models": "Provide at least one supported model identifier."},
        )

    # 1. Freeze identical holdout split + train-only preprocessor shared by all candidates
    x_train_raw, x_test_raw, y_train, y_test, train_indices, test_indices = (
        split_train_test(
            feature_rows=valid_rows,
            targets=targets,
            task_type=resolved_task_type,
            test_size=test_size,
            random_seed=random_seed,
        )
    )
    holdout_prep = TabularPreprocessor()
    x_train_holdout = holdout_prep.fit_transform(x_train_raw, feature_columns)
    x_test_holdout = holdout_prep.transform(x_test_raw)

    positive_class = (
        resolve_positive_risk_class(sorted({str(y) for y in targets}))
        if resolved_task_type == "classification"
        else None
    )

    split_fp = compute_split_fingerprint(
        train_indices=train_indices,
        test_indices=test_indices,
        feature_columns=feature_columns,
        random_seed=random_seed,
    )

    # 2. Freeze identical K-Fold CV partitions (preprocessors fitted strictly inside each fold)
    if enable_cv:
        cv_splits, cv_meta = generate_cv_splits(
            targets=targets,
            task_type=resolved_task_type,
            requested_folds=cv_folds,
            random_seed=random_seed,
        )
    else:
        cv_splits = []
        cv_meta = {
            "cv_strategy": "disabled",
            "requested_cv_folds": 0,
            "effective_cv_folds": 0,
            "cv_enabled": False,
            "small_sample_cv_warning": len(valid_rows) < SMALL_DATASET_ROW_THRESHOLD,
            "cv_reliability_note": "Cross-validation disabled by caller; holdout split only.",
            "cv_cap_reason": None,
        }

    # Precompute fold-isolated feature matrices ONCE so all candidates compare on identical preprocessed folds
    # while guaranteeing TabularPreprocessor is freshly fitted strictly on each fold's training split.
    prepared_folds: list[tuple[list[list[float]], list[Any], list[list[float]], list[Any]]] = []
    for tr_idx, te_idx in cv_splits:
        fold_x_tr_raw = [valid_rows[i] for i in tr_idx]
        fold_x_te_raw = [valid_rows[i] for i in te_idx]
        fold_y_tr = [targets[i] for i in tr_idx]
        fold_y_te = [targets[i] for i in te_idx]
        fold_prep = TabularPreprocessor()
        fold_x_tr = fold_prep.fit_transform(fold_x_tr_raw, feature_columns)
        fold_x_te = fold_prep.transform(fold_x_te_raw)
        prepared_folds.append((fold_x_tr, fold_y_tr, fold_x_te, fold_y_te))

    cv_metric_keys = (
        ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc", "pr_auc", "brier_score", "ece", "mce")
        if resolved_task_type == "classification"
        else ("mae", "mse", "rmse", "r2", "explained_variance")
    )

    candidate_results: list[dict[str, Any]] = []
    candidate_models_provenance: list[dict[str, Any]] = []
    for model_key in selected_models:
        if (time.perf_counter() - bench_start) > max_execution_seconds:
            candidate_results.append(
                {
                    "model_type": model_key,
                    "model_name": model_key,
                    "status": "skipped_timeout_guardrail",
                    "error": (
                        f"Skipped because elapsed benchmark runtime exceeded {max_execution_seconds:.1f}s guardrail."
                    ),
                }
            )
            candidate_models_provenance.append(
                {
                    "model_type": model_key,
                    "model_name": model_key,
                    "model_family": None,
                    "status": "skipped_timeout_guardrail",
                    "hyperparameters": {},
                }
            )
            continue

        try:
            holdout_model = create_model(
                task_type=resolved_task_type,
                model_type=model_key,
                random_state=random_seed,
            )
            holdout_metrics, ho_train_ms, ho_infer_ms = _evaluate_candidate_split(
                model=holdout_model,
                task_type=resolved_task_type,
                x_train=x_train_holdout,
                y_train=y_train,
                x_test=x_test_holdout,
                y_test=y_test,
                positive_class=positive_class,
            )

            fold_metric_lists: dict[str, list[float]] = {k: [] for k in cv_metric_keys}
            fold_train_times: list[float] = []
            fold_infer_times: list[float] = []
            completed_folds = 0
            timed_out_mid_cv = False

            for f_x_tr, f_y_tr, f_x_te, f_y_te in prepared_folds:
                if (time.perf_counter() - bench_start) > max_execution_seconds:
                    timed_out_mid_cv = True
                    break
                cv_model = create_model(
                    task_type=resolved_task_type,
                    model_type=model_key,
                    random_state=random_seed,
                )
                f_metrics, f_train_ms, f_infer_ms = _evaluate_candidate_split(
                    model=cv_model,
                    task_type=resolved_task_type,
                    x_train=f_x_tr,
                    y_train=f_y_tr,
                    x_test=f_x_te,
                    y_test=f_y_te,
                    positive_class=positive_class,
                )
                completed_folds += 1
                fold_train_times.append(f_train_ms)
                fold_infer_times.append(f_infer_ms)
                for mk in cv_metric_keys:
                    if f_metrics.get(mk) is not None:
                        fold_metric_lists[mk].append(float(f_metrics[mk]))

            cv_metrics_summary: dict[str, Any] = {
                mk: _mean_and_std(vals)
                for mk, vals in fold_metric_lists.items()
                if vals
            }

            cand_status = "ok" if not timed_out_mid_cv else "partial_timeout_guardrail"
            model_prov = extract_model_provenance(
                holdout_model, requested_model_type=model_key
            )
            candidate_models_provenance.append(
                {**model_prov, "status": cand_status}
            )

            candidate_results.append(
                {
                    "model_type": model_key,
                    "model_name": holdout_model.model_name,
                    "model_family": getattr(holdout_model, "model_family", "linear"),
                    "status": cand_status,
                    "holdout_metrics": holdout_metrics,
                    "holdout_train_time_ms": ho_train_ms,
                    "holdout_inference_time_ms": ho_infer_ms,
                    "cv_folds_completed": completed_folds,
                    "cv_metrics": cv_metrics_summary,
                    "cv_train_time_ms": _mean_and_std(fold_train_times),
                    "cv_inference_time_ms": _mean_and_std(fold_infer_times),
                }
            )
        except Exception as exc:
            candidate_models_provenance.append(
                {
                    "model_type": model_key,
                    "model_name": model_key,
                    "model_family": None,
                    "status": "failed",
                    "hyperparameters": {},
                }
            )
            candidate_results.append(
                {
                    "model_type": model_key,
                    "model_name": model_key,
                    "status": "failed",
                    "error_type": exc.__class__.__name__,
                    "error": str(exc),
                }
            )

    total_ms = round((time.perf_counter() - bench_start) * 1000.0, 2)
    validation_config = {
        "holdout_test_size": test_size,
        "random_seed": random_seed,
        "split_fingerprint": split_fp,
        "preprocessor_scope": "fit_per_training_split_only",
        "xai_computed_per_candidate": False,
        "max_execution_seconds": max_execution_seconds,
        **cv_meta,
    }
    provenance = build_benchmark_provenance(
        dataset_sha256=dataset_sha256,
        random_seed=random_seed,
        test_size=test_size,
        split_fingerprint=split_fp,
        task_type=resolved_task_type,
        train_rows=len(x_train_raw),
        test_rows=len(x_test_raw),
        total_valid_rows=len(valid_rows),
        validation_config=validation_config,
        preprocessor=holdout_prep,
        candidate_models_provenance=candidate_models_provenance,
    )

    return {
        "task_type": resolved_task_type,
        "target_column": target_column.strip(),
        "positive_class": positive_class,
        "dataset_summary": {
            "total_valid_rows": len(valid_rows),
            "raw_feature_count": len(feature_columns),
            "encoded_feature_count": len(holdout_prep.encoded_feature_names),
            "holdout_train_rows": len(x_train_raw),
            "holdout_test_rows": len(x_test_raw),
            "target_distribution": _summarize_target_distribution(targets, resolved_task_type),
        },
        "validation_config": validation_config,
        "candidates": candidate_results,
        "comparison_summary": _build_comparison_summary(
            task_type=resolved_task_type,
            candidates=candidate_results,
        ),
        "total_benchmark_time_ms": total_ms,
        "provenance": provenance,
    }
