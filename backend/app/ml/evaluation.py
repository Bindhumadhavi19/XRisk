"""
Task-appropriate model evaluation metrics and diagnostics.

Classification and regression metrics are strictly separated so
classification metrics are never reported for regression or vice versa.
"""

import math
from typing import Any

from app.ml.models import create_model
from app.ml.preprocessing import TabularPreprocessor
from app.ml.risk_mapping import resolve_positive_risk_class

MIN_CONFORMAL_CALIBRATION_ROWS = 9
MIN_CONFORMAL_TOTAL_TRAIN_ROWS = 20
DEFAULT_CONFORMAL_ALPHA = 0.10
SMALL_HOLDOUT_ROW_THRESHOLD = 15
SMALL_DATASET_ROW_THRESHOLD = 50
CLASS_IMBALANCE_RATIO_THRESHOLD = 4.0


def _compute_binary_roc_auc(
    y_true: list[str],
    y_proba: list[dict[str, float]],
    positive_class: str,
) -> float | None:
    """
    Compute exact binary ROC-AUC using the Mann-Whitney U / Wilcoxon rank-sum
    statistic when both positive and negative classes are present in y_true.
    """
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    for yt, prob_map in zip(y_true, y_proba):
        score = float(prob_map.get(positive_class, 0.0))
        if str(yt) == positive_class:
            pos_scores.append(score)
        else:
            neg_scores.append(score)

    if not pos_scores or not neg_scores:
        return None

    wins = 0.0
    for ps in pos_scores:
        for ns in neg_scores:
            if ps > ns:
                wins += 1.0
            elif abs(ps - ns) <= 1e-12:
                wins += 0.5

    total_pairs = len(pos_scores) * len(neg_scores)
    return round(wins / total_pairs, 4) if total_pairs > 0 else None


def _compute_binary_pr_auc(
    y_true: list[str],
    y_proba: list[dict[str, float]],
    positive_class: str,
) -> float | None:
    """
    Compute exact Average Precision (step-wise PR-AUC) when both positive and
    negative classes exist in y_true; returns None if undefined.
    """
    scored = [
        (float(pm.get(positive_class, 0.0)), 1 if str(yt) == positive_class else 0)
        for yt, pm in zip(y_true, y_proba)
    ]
    total_pos = sum(label for _, label in scored)
    total_neg = len(scored) - total_pos
    if total_pos == 0 or total_neg == 0:
        return None

    # Aggregate tied scores together so ordering never introduces bias
    by_score: dict[float, list[int]] = {}
    for score, label in scored:
        by_score.setdefault(score, []).append(label)

    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    for score in sorted(by_score.keys(), reverse=True):
        labels_at_score = by_score[score]
        pos_here = sum(labels_at_score)
        neg_here = len(labels_at_score) - pos_here
        tp += pos_here
        fp += neg_here
        if pos_here > 0:
            recall = tp / total_pos
            precision = tp / (tp + fp)
            ap += (recall - prev_recall) * precision
            prev_recall = recall

    return round(max(0.0, min(1.0, ap)), 4)


def compute_calibration_summary(
    y_true: list[str],
    y_proba: list[dict[str, float]] | None,
    *,
    classes: list[str] | None = None,
    positive_class: str | None = None,
    n_bins: int = 5,
) -> dict[str, Any]:
    """
    Compute ECE, MCE, and reliability bins for binary and multiclass targets.

    Returns explicit unavailable metadata when probabilities or samples are absent,
    never substituting 0.0 for missing calibration metrics.
    """
    n = len(y_true)
    if n == 0 or not y_proba or len(y_proba) != n:
        return {
            "status": "unavailable",
            "reason": "Predicted class probabilities are required to compute calibration metrics.",
            "calibration_mode": None,
            "ece": None,
            "mce": None,
            "sample_count": n,
            "n_bins": n_bins,
            "calibration_bins": [],
        }

    labels = (
        list(classes)
        if classes
        else sorted({str(y) for y in y_true} | {str(k) for pm in y_proba for k in pm.keys()})
    )
    if len(labels) < 2:
        return {
            "status": "unavailable",
            "reason": "At least two target classes are required for probability calibration analysis.",
            "calibration_mode": None,
            "ece": None,
            "mce": None,
            "sample_count": n,
            "n_bins": n_bins,
            "calibration_bins": [],
        }

    is_binary = len(labels) == 2
    if is_binary:
        pos_cls = (
            positive_class
            if (positive_class and positive_class in labels)
            else resolve_positive_risk_class(labels)
        )
        mode = "binary_positive_class"
        samples = [
            (
                1.0 if str(yt) == pos_cls else 0.0,
                max(0.0, min(1.0, float(pm.get(pos_cls, 0.0)))),
            )
            for yt, pm in zip(y_true, y_proba)
        ]
    else:
        pos_cls = None
        mode = "multiclass_top_class_confidence"
        samples = []
        for yt, pm in zip(y_true, y_proba):
            if pm:
                best_cls, best_prob = max(pm.items(), key=lambda kv: float(kv[1]))
                top_prob = max(0.0, min(1.0, float(best_prob)))
                correct_ind = 1.0 if str(best_cls) == str(yt) else 0.0
            else:
                top_prob = 0.0
                correct_ind = 0.0
            samples.append((correct_ind, top_prob))

    cal_bins: list[dict[str, Any]] = []
    ece_acc = 0.0
    mce_val = 0.0
    non_empty_bins = 0
    step = 1.0 / n_bins

    for b in range(n_bins):
        low_p = b * step
        high_p = (b + 1) * step
        in_bin = [
            pair
            for pair in samples
            if (low_p <= pair[1] < high_p) or (b == n_bins - 1 and low_p <= pair[1] <= 1.0)
        ]
        if in_bin:
            non_empty_bins += 1
            mean_pred = sum(p[1] for p in in_bin) / len(in_bin)
            obs_rate = sum(p[0] for p in in_bin) / len(in_bin)
            gap = abs(obs_rate - mean_pred)
            ece_acc += (len(in_bin) / n) * gap
            if gap > mce_val:
                mce_val = gap
            mean_pred_out = round(mean_pred, 4)
            obs_rate_out = round(obs_rate, 4)
            empty_flag = False
        else:
            mean_pred_out = round((low_p + high_p) / 2.0, 2)
            obs_rate_out = 0.0
            empty_flag = True

        cal_bins.append(
            {
                "bin_range": f"{int(round(low_p * 100))}–{int(round(high_p * 100))}%",
                "count": len(in_bin),
                "mean_predicted_prob": mean_pred_out,
                "observed_positive_rate": obs_rate_out,
                "empty": empty_flag,
            }
        )

    return {
        "status": "ok",
        "calibration_mode": mode,
        "positive_class": pos_cls,
        "ece": round(ece_acc, 4),
        "mce": round(mce_val, 4),
        "sample_count": n,
        "n_bins": n_bins,
        "non_empty_bins": non_empty_bins,
        "calibration_bins": cal_bins,
        "note": (
            f"Computed over {n} holdout prediction(s) across {non_empty_bins}/{n_bins} populated bins. "
            "Empirical bin statistics reflect holdout reliability only and are not guaranteed out-of-distribution."
        ),
    }


def evaluate_classification(
    y_true: list[str],
    y_pred: list[str],
    y_proba: list[dict[str, float]] | None = None,
    positive_class: str | None = None,
) -> dict[str, Any]:
    """Compute classification-only metrics: accuracy, macro precision/recall/F1, Brier, ECE, MCE, and binary ROC-AUC/PR-AUC."""
    n = len(y_true)
    if n == 0:
        return {
            "accuracy": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "f1_macro": 0.0,
        }

    classes = sorted(set(str(y) for y in y_true) | set(str(y) for y in y_pred))
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if str(yt) == str(yp))
    accuracy = correct / n

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if str(yt) == cls and str(yp) == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if str(yt) != cls and str(yp) == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if str(yt) == cls and str(yp) != cls)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    metrics: dict[str, Any] = {
        "accuracy": round(accuracy, 4),
        "precision_macro": round(sum(precisions) / len(classes), 4),
        "recall_macro": round(sum(recalls) / len(classes), 4),
        "f1_macro": round(sum(f1s) / len(classes), 4),
    }

    if y_proba and len(y_proba) == n:
        sq_errors: list[float] = []
        for yt, prob_map in zip(y_true, y_proba):
            yt_str = str(yt)
            for cls in classes:
                target_indicator = 1.0 if cls == yt_str else 0.0
                pred_prob = float(prob_map.get(cls, 0.0))
                sq_errors.append((pred_prob - target_indicator) ** 2)
        metrics["brier_score"] = round(sum(sq_errors) / max(1, len(sq_errors)), 4)

        cal_summary = compute_calibration_summary(
            y_true, y_proba, classes=classes, positive_class=positive_class
        )
        if cal_summary.get("status") == "ok":
            metrics["ece"] = cal_summary["ece"]
            metrics["mce"] = cal_summary["mce"]

        if len(classes) == 2:
            pos_cls = (
                positive_class
                if (positive_class and positive_class in classes)
                else resolve_positive_risk_class(classes)
            )
            roc_auc = _compute_binary_roc_auc(y_true, y_proba, pos_cls)
            if roc_auc is not None:
                metrics["roc_auc"] = roc_auc
            pr_auc = _compute_binary_pr_auc(y_true, y_proba, pos_cls)
            if pr_auc is not None:
                metrics["pr_auc"] = pr_auc
            metrics["positive_class"] = pos_cls

    return metrics


def build_classification_diagnostics(
    y_true: list[str],
    y_pred: list[str],
    classes: list[str] | None = None,
    y_proba: list[dict[str, float]] | None = None,
    positive_class: str | None = None,
) -> dict[str, Any]:
    """
    Build confusion matrix, per-class metrics, ROC/PR curve points, and
    binary/multiclass probability calibration diagnostics.
    """
    labels = (
        list(classes)
        if classes
        else sorted(set(str(y) for y in y_true) | set(str(y) for y in y_pred))
    )
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
    size = len(labels)
    matrix = [[0 for _ in range(size)] for _ in range(size)]

    for yt, yp in zip(y_true, y_pred):
        r = label_to_idx.get(str(yt))
        c = label_to_idx.get(str(yp))
        if r is not None and c is not None:
            matrix[r][c] += 1

    per_class: list[dict[str, Any]] = []
    for idx, cls in enumerate(labels):
        tp = matrix[idx][idx]
        fp = sum(matrix[r][idx] for r in range(size) if r != idx)
        fn = sum(matrix[idx][c] for c in range(size) if c != idx)
        support = sum(matrix[idx])

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_class.append(
            {
                "class_label": cls,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "support": support,
            }
        )

    diagnostics: dict[str, Any] = {
        "confusion_matrix": {
            "labels": labels,
            "matrix": matrix,
        },
        "per_class_metrics": per_class,
    }

    cal_summary = compute_calibration_summary(
        y_true, y_proba, classes=labels, positive_class=positive_class
    )
    diagnostics["calibration_summary"] = {
        k: v for k, v in cal_summary.items() if k != "calibration_bins"
    }
    if cal_summary.get("calibration_bins"):
        diagnostics["calibration_bins"] = cal_summary["calibration_bins"]

    # Binary ROC & PR curves when both positive and negative classes exist in y_true
    if len(labels) == 2 and y_proba and len(y_proba) == len(y_true):
        pos_cls = (
            positive_class
            if (positive_class and positive_class in labels)
            else resolve_positive_risk_class(labels)
        )
        diagnostics["positive_class"] = pos_cls

        total_pos = sum(1 for yt in y_true if str(yt) == pos_cls)
        total_neg = len(y_true) - total_pos
        if total_pos > 0 and total_neg > 0:
            thresholds = [round(t / 10.0, 2) for t in range(10, -1, -1)]
            roc_points: list[dict[str, float]] = []
            pr_points: list[dict[str, float]] = []
            for thresh in thresholds:
                tp = sum(
                    1
                    for yt, pm in zip(y_true, y_proba)
                    if str(yt) == pos_cls and float(pm.get(pos_cls, 0.0)) >= thresh
                )
                fp = sum(
                    1
                    for yt, pm in zip(y_true, y_proba)
                    if str(yt) != pos_cls and float(pm.get(pos_cls, 0.0)) >= thresh
                )
                tpr = round(tp / total_pos, 4)
                fpr = round(fp / total_neg, 4)
                prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 1.0
                roc_points.append({"threshold": thresh, "fpr": fpr, "tpr": tpr})
                pr_points.append({"threshold": thresh, "recall": tpr, "precision": prec})

            diagnostics["roc_curve"] = roc_points
            diagnostics["pr_curve"] = pr_points

    return diagnostics


def evaluate_regression(
    y_true: list[float],
    y_pred: list[float],
) -> dict[str, float]:
    """Compute regression-only metrics: MAE, MSE, RMSE, R2, and Explained Variance."""
    n = len(y_true)
    if n == 0:
        return {
            "mae": 0.0,
            "mse": 0.0,
            "rmse": 0.0,
            "r2": 0.0,
            "explained_variance": 0.0,
        }

    abs_errors = [abs(yt - yp) for yt, yp in zip(y_true, y_pred)]
    sq_errors = [(yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)]

    mae = sum(abs_errors) / n
    mse = sum(sq_errors) / n
    rmse = math.sqrt(mse)

    mean_true = sum(y_true) / n
    ss_tot = sum((yt - mean_true) ** 2 for yt in y_true)
    ss_res = sum(sq_errors)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    residuals = [yt - yp for yt, yp in zip(y_true, y_pred)]
    mean_res = sum(residuals) / n
    var_res = sum((r - mean_res) ** 2 for r in residuals) / n
    var_y = ss_tot / n
    explained_var = 1.0 - (var_res / var_y) if var_y > 1e-12 else 0.0

    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "explained_variance": round(explained_var, 4),
    }


def build_regression_diagnostics(
    y_true: list[float],
    y_pred: list[float],
) -> dict[str, Any]:
    """Compute residual summary, residual histogram bins, and actual-vs-predicted points."""
    if not y_true:
        return {}
    residuals = [round(float(yt) - float(yp), 4) for yt, yp in zip(y_true, y_pred)]
    abs_res = [abs(r) for r in residuals]
    min_r = min(residuals)
    max_r = max(residuals)
    span = (max_r - min_r) if (max_r - min_r) > 1e-9 else 1.0
    bin_w = span / 5.0

    hist_bins: list[dict[str, Any]] = []
    for b in range(5):
        lo = min_r + b * bin_w
        hi = min_r + (b + 1) * bin_w
        cnt = sum(
            1
            for r in residuals
            if (lo <= r < hi) or (b == 4 and lo <= r <= hi + 1e-9)
        )
        hist_bins.append(
            {
                "range": f"{lo:.2f} to {hi:.2f}",
                "bin_start": round(lo, 2),
                "bin_end": round(hi, 2),
                "count": cnt,
            }
        )

    scatter_points = [
        {
            "actual": round(float(yt), 4),
            "predicted": round(float(yp), 4),
            "residual": round(float(yt) - float(yp), 4),
        }
        for yt, yp in list(zip(y_true, y_pred))[:40]
    ]

    return {
        "residual_summary": {
            "min_residual": round(min_r, 4),
            "max_residual": round(max_r, 4),
            "mean_residual": round(sum(residuals) / len(residuals), 4),
            "max_abs_error": round(max(abs_res), 4),
        },
        "residual_histogram": hist_bins,
        "scatter_points": scatter_points,
    }


def assess_sample_and_imbalance_warnings(
    *,
    task_type: str,
    total_valid_rows: int,
    train_rows: int,
    test_rows: int,
    y_train: list[Any] | None = None,
    y_test: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Generate honest reliability warnings for small holdout samples, class imbalance,
    or classes missing from the holdout test split.
    """
    from collections import Counter

    warnings_list: list[dict[str, Any]] = []

    if total_valid_rows < SMALL_DATASET_ROW_THRESHOLD or test_rows < SMALL_HOLDOUT_ROW_THRESHOLD:
        warnings_list.append(
            {
                "code": "SMALL_SAMPLE_WARNING",
                "severity": "warning",
                "message": (
                    f"Small sample size ({total_valid_rows} valid rows; {test_rows} holdout test rows). "
                    "Holdout evaluation metrics and calibration bins may exhibit high discrete variance."
                ),
                "total_valid_rows": int(total_valid_rows),
                "test_rows": int(test_rows),
            }
        )

    if task_type == "classification" and y_train is not None and y_test is not None:
        train_counts = Counter(str(y) for y in y_train)
        test_counts = Counter(str(y) for y in y_test)
        combined = Counter(str(y) for y in list(y_train) + list(y_test))

        missing_in_test = sorted(set(train_counts.keys()) - set(test_counts.keys()))
        if missing_in_test:
            warnings_list.append(
                {
                    "code": "MISSING_HOLDOUT_CLASSES",
                    "severity": "warning",
                    "message": (
                        f"Class(es) {', '.join(missing_in_test)} appear in training rows but are absent from holdout evaluation; "
                        "affected per-class support is zero."
                    ),
                    "missing_classes": missing_in_test,
                }
            )

        if combined:
            min_cnt = min(combined.values())
            max_cnt = max(combined.values())
            ratio = round(max_cnt / max(1, min_cnt), 2)
            if ratio >= CLASS_IMBALANCE_RATIO_THRESHOLD or min_cnt < 5:
                warnings_list.append(
                    {
                        "code": "CLASS_IMBALANCE_WARNING",
                        "severity": "warning",
                        "message": (
                            f"Class imbalance detected (majority-to-minority ratio {ratio}:1, min class count {min_cnt}). "
                            "Accuracy alone can appear inflated; inspect Macro F1, PR-AUC, and per-class recall."
                        ),
                        "imbalance_ratio": ratio,
                        "min_class_count": min_cnt,
                        "class_counts": dict(sorted(combined.items())),
                    }
                )

    return warnings_list


def compute_split_conformal_regression_uncertainty(
    *,
    x_train_raw: list[dict[str, Any]],
    y_train: list[float],
    feature_columns: list[str],
    model_type: str | None = None,
    random_seed: int = 42,
    alpha: float = DEFAULT_CONFORMAL_ALPHA,
    cal_fraction: float = 0.25,
    y_test: list[float] | None = None,
    y_pred_test: list[float] | None = None,
) -> dict[str, Any]:
    """
    Compute leakage-free split-conformal prediction interval radius using a
    strictly separate calibration partition held out from training rows.

    Residuals are NEVER taken from in-sample training predictions. Returns an explicit
    unavailable status and reason when sample size is insufficient for valid quantile bounds.
    """
    import random

    nominal_coverage = round(1.0 - float(alpha), 4)
    if not (0.01 <= alpha <= 0.49):
        return {
            "status": "unavailable",
            "method": "split_conformal",
            "nominal_coverage": nominal_coverage,
            "alpha": float(alpha),
            "reason": f"Invalid conformal alpha={alpha}; must be between 0.01 and 0.49.",
        }

    n_train = len(x_train_raw)
    min_cal_needed = max(
        MIN_CONFORMAL_CALIBRATION_ROWS,
        int(math.ceil((1.0 - alpha) / alpha)),
    )
    if n_train < MIN_CONFORMAL_TOTAL_TRAIN_ROWS:
        return {
            "status": "unavailable",
            "method": "split_conformal",
            "nominal_coverage": nominal_coverage,
            "alpha": float(alpha),
            "calibration_rows": 0,
            "required_min_calibration_rows": min_cal_needed,
            "reason": (
                f"Insufficient training rows ({n_train}) for leakage-free split-conformal calibration; "
                f"at least {MIN_CONFORMAL_TOTAL_TRAIN_ROWS} training rows and {min_cal_needed} dedicated "
                f"calibration rows are required for {int(nominal_coverage * 100)}% finite-sample intervals."
            ),
        }

    n_cal = max(min_cal_needed, int(round(n_train * cal_fraction)))
    if (n_train - n_cal) < 10:
        return {
            "status": "unavailable",
            "method": "split_conformal",
            "nominal_coverage": nominal_coverage,
            "alpha": float(alpha),
            "calibration_rows": max(0, n_train - 10),
            "required_min_calibration_rows": min_cal_needed,
            "reason": (
                f"Training partition ({n_train} rows) cannot reserve {min_cal_needed} calibration rows "
                f"while retaining at least 10 proper-training rows for valid split-conformal inference."
            ),
        }

    indices = list(range(n_train))
    rng = random.Random(int(random_seed) + 101)
    rng.shuffle(indices)
    cal_indices = indices[:n_cal]
    proper_indices = indices[n_cal:]

    x_proper_raw = [x_train_raw[i] for i in proper_indices]
    y_proper = [float(y_train[i]) for i in proper_indices]
    x_cal_raw = [x_train_raw[i] for i in cal_indices]
    y_cal = [float(y_train[i]) for i in cal_indices]

    cal_preprocessor = TabularPreprocessor()
    x_proper_enc = cal_preprocessor.fit_transform(x_proper_raw, feature_columns)
    x_cal_enc = cal_preprocessor.transform(x_cal_raw)

    cal_model = create_model(
        task_type="regression",
        model_type=model_type,
        random_state=random_seed,
    )
    cal_model.fit(x_proper_enc, y_proper)
    y_cal_pred = [float(v) for v in cal_model.predict(x_cal_enc)]

    cal_residuals = sorted(abs(yt - yp) for yt, yp in zip(y_cal, y_cal_pred))
    quantile_rank = min(n_cal, max(1, int(math.ceil((1.0 - alpha) * (n_cal + 1)))))
    q_radius = float(cal_residuals[quantile_rank - 1])

    empirical_holdout_coverage: float | None = None
    if y_test and y_pred_test and len(y_test) == len(y_pred_test):
        covered = sum(
            1
            for yt, yp in zip(y_test, y_pred_test)
            if (float(yp) - q_radius) <= float(yt) <= (float(yp) + q_radius)
        )
        empirical_holdout_coverage = round(covered / len(y_test), 4)

    return {
        "status": "ok",
        "method": "split_conformal",
        "nominal_coverage": nominal_coverage,
        "alpha": float(alpha),
        "proper_train_rows": len(proper_indices),
        "calibration_rows": n_cal,
        "residuals_source": "dedicated_calibration_partition_only",
        "interval_half_width": round(q_radius, 4),
        "empirical_holdout_coverage": empirical_holdout_coverage,
        "note": (
            f"Split-conformal {int(nominal_coverage * 100)}% marginal prediction interval "
            f"(±{round(q_radius, 4)}) calibrated on {n_cal} held-out calibration rows; "
            "represents marginal coverage assuming exchangeability, NOT guaranteed individual certainty."
        ),
    }


def format_conformal_interval_for_prediction(
    predicted_value: float,
    uncertainty_meta: dict[str, Any],
) -> dict[str, Any]:
    """Attach symmetric conformal interval bounds or explicit unavailable state to a regression point estimate."""
    if uncertainty_meta.get("status") != "ok":
        return {
            "status": "unavailable",
            "method": "split_conformal",
            "nominal_coverage": uncertainty_meta.get("nominal_coverage", 0.9),
            "reason": uncertainty_meta.get("reason", "Conformal prediction interval unavailable."),
        }

    half_width = float(uncertainty_meta["interval_half_width"])
    val = float(predicted_value)
    return {
        "status": "ok",
        "method": "split_conformal",
        "nominal_coverage": uncertainty_meta["nominal_coverage"],
        "lower_bound": round(val - half_width, 4),
        "upper_bound": round(val + half_width, 4),
        "half_width": round(half_width, 4),
        "note": uncertainty_meta.get("note"),
    }
