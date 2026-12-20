"""
Advanced model explainability engine for XRisk (SHAP LinearExplainer & LIME).

Design principles:
1. Genuine library computation only (`shap.LinearExplainer` and `lime.lime_tabular.LimeTabularExplainer`).
   Never fabricate SHAP or LIME payloads when libraries are missing or fail.
2. Strict positive/adverse class alignment for classification (`resolve_positive_risk_class`),
   using binary log-odds differences `(w_pos - w_neg, b_pos - b_neg)` for SHAP and
   `labels=(pos_idx,)` for LIME so positive contributions always indicate higher adverse risk.
3. Original feature-domain perturbation for LIME (`predict_fn` transforms raw/ordinal domain
   samples back through the train-fitted `TabularPreprocessor`) so categorical one-hot mutual
   exclusivity and Z-score scaling constraints are strictly respected.
4. Controlled latency: SHAP runs analytically (`O(D)`) across primary and returned holdout rows,
   while LIME runs strictly on the single primary prediction only.
5. Non-blocking resilience: failures isolate cleanly to `{"status": "unavailable", "reason": ...}`
   while preserving XRisk's baseline standardized coefficient explanations.
"""

from __future__ import annotations

import itertools
import math
import time
from typing import Any

from flask import current_app, has_app_context

from app.ml.dataset import is_missing, try_parse_float
from app.ml.preprocessing import TabularPreprocessor
from app.ml.risk_mapping import resolve_positive_risk_class

DEFAULT_SHAP_BACKGROUND_ROWS = 200
DEFAULT_LIME_NUM_SAMPLES = 600
DEFAULT_LIME_MAX_BACKGROUND_ROWS = 1000
DEFAULT_XAI_MAX_EXECUTION_SECONDS = 15.0
DEFAULT_XAI_STABILITY_MAX_SEEDS = 5
LOW_LIME_FIDELITY_THRESHOLD = 0.50


def resolve_xai_limits(
    *,
    max_execution_seconds: float | None = None,
    shap_max_background_rows: int | None = None,
    lime_num_samples: int | None = None,
    lime_max_background_rows: int | None = None,
    stability_max_seeds: int | None = None,
) -> dict[str, Any]:
    """Resolve effective XAI time and sample limits from Flask config or defaults."""
    cfg = current_app.config if has_app_context() else {}
    return {
        "max_execution_seconds": float(
            max_execution_seconds
            if max_execution_seconds is not None
            else cfg.get("XAI_MAX_EXECUTION_SECONDS", DEFAULT_XAI_MAX_EXECUTION_SECONDS)
        ),
        "shap_max_background_rows": max(
            1,
            int(
                shap_max_background_rows
                if shap_max_background_rows is not None
                else cfg.get("XAI_SHAP_MAX_BACKGROUND_ROWS", DEFAULT_SHAP_BACKGROUND_ROWS)
            ),
        ),
        "lime_num_samples": max(
            50,
            int(
                lime_num_samples
                if lime_num_samples is not None
                else cfg.get("XAI_LIME_NUM_SAMPLES", DEFAULT_LIME_NUM_SAMPLES)
            ),
        ),
        "lime_max_background_rows": max(
            10,
            int(
                lime_max_background_rows
                if lime_max_background_rows is not None
                else cfg.get("XAI_LIME_MAX_BACKGROUND_ROWS", DEFAULT_LIME_MAX_BACKGROUND_ROWS)
            ),
        ),
        "stability_max_seeds": max(
            2,
            min(
                5,
                int(
                    stability_max_seeds
                    if stability_max_seeds is not None
                    else cfg.get("XAI_STABILITY_MAX_SEEDS", DEFAULT_XAI_STABILITY_MAX_SEEDS)
                ),
            ),
        ),
    }


def _import_shap_stack() -> tuple[Any, Any]:
    """Lazy-import NumPy and SHAP so dependency failures degrade safely."""
    import numpy as np
    import shap

    return np, shap


def _import_lime_stack() -> tuple[Any, Any]:
    """Lazy-import NumPy and LIME so dependency failures degrade safely."""
    import numpy as np
    from lime.lime_tabular import LimeTabularExplainer

    return np, LimeTabularExplainer


def _resolve_linear_spec(
    *,
    task_type: str,
    model: Any,
    positive_class: str | None = None,
) -> tuple[list[float], float, str | None, str]:
    """
    Extract `(weights, intercept, resolved_positive_class, target_space)` for
    exact linear Shapley computation aligned with the positive risk class.
    """
    if task_type == "classification":
        classes = list(getattr(model, "classes_", []))
        pos_cls = (
            positive_class
            if (positive_class and positive_class in classes)
            else resolve_positive_risk_class(classes)
        )
        pos_idx = classes.index(pos_cls) if pos_cls in classes else 0

        if len(classes) == 2:
            neg_idx = 1 - pos_idx
            w_pos = model.weights_[pos_idx]
            w_neg = model.weights_[neg_idx]
            weights = [float(wp) - float(wn) for wp, wn in zip(w_pos, w_neg)]
            intercept = float(model.biases_[pos_idx]) - float(model.biases_[neg_idx])
            return weights, intercept, pos_cls, "log_odds"

        weights = [float(w) for w in model.weights_[pos_idx]]
        intercept = float(model.biases_[pos_idx])
        return weights, intercept, pos_cls, "class_logit"

    weights = [float(w) for w in model.weights_]
    intercept = float(model.intercept_)
    return weights, intercept, None, "target_units"


def _aggregate_encoded_shap_row(
    shap_row: list[float],
    encoded_to_source_feature: list[str],
) -> dict[str, float]:
    """Aggregate encoded (including one-hot) Shapley values back to source features."""
    by_source: dict[str, float] = {}
    for phi_j, src_name in zip(shap_row, encoded_to_source_feature):
        by_source[src_name] = by_source.get(src_name, 0.0) + float(phi_j)
    return by_source


def _format_shap_instance(
    *,
    shap_row: list[float],
    encoded_to_source_feature: list[str],
    raw_model_output: float,
    base_value: float,
    target_space: str,
    positive_class: str | None,
    explainer_name: str = "LinearExplainer",
    top_k: int = 6,
) -> dict[str, Any]:
    """Build compact per-instance SHAP explanation with exact additivity check."""
    by_source = _aggregate_encoded_shap_row(shap_row, encoded_to_source_feature)
    shap_pred = base_value + sum(float(phi) for phi in shap_row)
    additivity_error = abs(shap_pred - raw_model_output)

    ranked = sorted(by_source.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
    space_label = (
        f"log-odds toward '{positive_class}'"
        if target_space == "log_odds" and positive_class
        else (
            f"predicted probability for '{positive_class}'"
            if target_space == "probability" and positive_class
            else (
                f"class logit for '{positive_class}'"
                if target_space == "class_logit" and positive_class
                else "predicted target output"
            )
        )
    )

    top_factors: list[dict[str, Any]] = []
    for feat, val in ranked:
        if val > 0:
            effect = "increases_predicted_target"
            plain = f"SHAP pushes {space_label} higher (+{val:.4f})."
        elif val < 0:
            effect = "decreases_predicted_target"
            plain = f"SHAP pushes {space_label} lower ({val:.4f})."
        else:
            effect = "neutral"
            plain = "SHAP contribution is neutral (0.0000) relative to baseline."

        top_factors.append(
            {
                "feature": feat,
                "contribution": round(val, 4),
                "effect": effect,
                "plain_english": plain,
            }
        )

    return {
        "status": "ok",
        "explainer": explainer_name,
        "target_space": target_space,
        "positive_class": positive_class,
        "base_value": round(float(base_value), 4),
        "prediction_value": round(float(shap_pred), 4),
        "additivity_error": round(float(additivity_error), 6),
        "top_factors": top_factors,
    }


def _aggregate_background_shap(
    *,
    bg_shap: Any,
    encoded_to_source_feature: list[str],
    target_phrase: str,
    weights: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate background Shapley values back to source features for global ranking."""
    source_abs_sums: dict[str, float] = {}
    source_signed_sums: dict[str, float] = {}
    source_counts: dict[str, int] = {}
    n_cols = bg_shap.shape[1]
    for col_idx, src_name in enumerate(encoded_to_source_feature):
        source_counts[src_name] = source_counts.get(src_name, 0) + 1
        if col_idx >= n_cols:
            continue

    for row_vals in bg_shap.tolist():
        agg = _aggregate_encoded_shap_row(row_vals, encoded_to_source_feature)
        for src_name, phi_val in agg.items():
            source_abs_sums[src_name] = source_abs_sums.get(src_name, 0.0) + abs(phi_val)
            source_signed_sums[src_name] = source_signed_sums.get(src_name, 0.0) + phi_val

    n_bg = max(1, len(bg_shap))
    mean_abs = {k: v / n_bg for k, v in source_abs_sums.items()}
    mean_signed = {k: source_signed_sums[k] / n_bg for k in source_abs_sums}
    total_mean_abs = sum(mean_abs.values()) or 1.0

    global_importances: list[dict[str, Any]] = []
    for src_name, mag in sorted(mean_abs.items(), key=lambda kv: kv[1], reverse=True):
        norm_imp = mag / total_mean_abs
        if weights is not None:
            directional_ref = sum(
                float(w) for w, s in zip(weights, encoded_to_source_feature) if s == src_name
            )
        else:
            directional_ref = mean_signed[src_name]

        if source_counts.get(src_name, 1) > 1:
            direction = "categorical_group"
            plain_desc = (
                f"Categorical feature '{src_name}' accounts for {norm_imp * 100:.1f}% "
                f"of mean |SHAP| magnitude across its encoded categories."
            )
        elif weights is None:
            direction = "non_linear" if mag > 1e-9 else "neutral"
            plain_desc = (
                f"Feature '{src_name}' accounts for {norm_imp * 100:.1f}% of global "
                f"mean |SHAP| impact in {target_phrase}."
            )
        elif directional_ref > 1e-9:
            direction = "positive"
            plain_desc = (
                f"Higher values of '{src_name}' yield positive Shapley shifts in {target_phrase} "
                f"({norm_imp * 100:.1f}% share of global mean |SHAP|)."
            )
        elif directional_ref < -1e-9:
            direction = "negative"
            plain_desc = (
                f"Higher values of '{src_name}' yield negative Shapley shifts in {target_phrase} "
                f"({norm_imp * 100:.1f}% share of global mean |SHAP|)."
            )
        else:
            direction = "neutral"
            plain_desc = f"'{src_name}' has near-zero mean |SHAP| impact."

        global_importances.append(
            {
                "feature": src_name,
                "importance": round(norm_imp, 4),
                "mean_abs_shap": round(mag, 4),
                "signed_mean_shap": round(mean_signed[src_name], 4),
                "direction": direction,
                "plain_english": plain_desc,
            }
        )
    return global_importances


def _shap_target_phrase(target_space: str, pos_cls: str | None) -> str:
    if target_space == "log_odds" and pos_cls:
        return f"log-odds toward '{pos_cls}'"
    if target_space == "probability" and pos_cls:
        return f"predicted probability for '{pos_cls}'"
    if target_space == "class_logit" and pos_cls:
        return f"logit for '{pos_cls}'"
    return "predicted target"


def _compute_linear_shap_explanations(
    *,
    task_type: str,
    model: Any,
    x_train_encoded: list[list[float]],
    encoded_to_source_feature: list[str],
    instance_rows_encoded: list[list[float]],
    positive_class: str | None = None,
    top_k: int = 6,
    max_background_rows: int | None = None,
    max_execution_seconds: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    limits = resolve_xai_limits(
        max_execution_seconds=max_execution_seconds,
        shap_max_background_rows=max_background_rows,
    )
    time_limit = limits["max_execution_seconds"]
    bg_cap = limits["shap_max_background_rows"]
    start_ts = time.perf_counter()

    try:
        if time_limit <= 0:
            raise TimeoutError(
                f"SHAP LinearExplainer skipped: execution time limit ({time_limit:.2f}s) exceeded."
            )

        np, shap = _import_shap_stack()
        if not x_train_encoded:
            raise ValueError("Empty training background matrix for SHAP LinearExplainer.")

        weights, intercept, resolved_pos_cls, target_space = _resolve_linear_spec(
            task_type=task_type,
            model=model,
            positive_class=positive_class,
        )

        bg_rows = x_train_encoded[:bg_cap]
        bg_np = np.asarray(bg_rows, dtype=float)
        coef_np = np.asarray(weights, dtype=float)

        masker = shap.maskers.Independent(bg_np, max_samples=len(bg_rows))
        explainer = shap.LinearExplainer((coef_np, float(intercept)), masker)
        base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

        bg_shap = np.asarray(explainer.shap_values(bg_np), dtype=float)
        if bg_shap.ndim == 1:
            bg_shap = bg_shap.reshape(1, -1)

        if (time.perf_counter() - start_ts) > time_limit:
            raise TimeoutError(
                f"SHAP LinearExplainer exceeded execution time limit ({time_limit:.2f}s)."
            )

        global_importances = _aggregate_background_shap(
            bg_shap=bg_shap,
            encoded_to_source_feature=encoded_to_source_feature,
            target_phrase=_shap_target_phrase(target_space, resolved_pos_cls),
            weights=weights,
        )

        global_meta = {
            "status": "ok",
            "explainer": "LinearExplainer",
            "feature_perturbation": "interventional",
            "target_space": target_space,
            "positive_class": resolved_pos_cls,
            "base_value": round(base_value, 4),
            "background_sample_count": len(bg_rows),
            "background_capped": len(x_train_encoded) > len(bg_rows),
            "global_importances": global_importances,
        }

        if not instance_rows_encoded:
            return global_meta, []

        inst_np = np.asarray(instance_rows_encoded, dtype=float)
        inst_shap = np.asarray(explainer.shap_values(inst_np), dtype=float)
        if inst_shap.ndim == 1:
            inst_shap = inst_shap.reshape(1, -1)

        per_instance: list[dict[str, Any]] = []
        for enc_row, shap_vec in zip(instance_rows_encoded, inst_shap.tolist()):
            raw_pred = intercept + sum(float(w) * float(x) for w, x in zip(weights, enc_row))
            per_instance.append(
                _format_shap_instance(
                    shap_row=shap_vec,
                    encoded_to_source_feature=encoded_to_source_feature,
                    raw_model_output=raw_pred,
                    base_value=base_value,
                    target_space=target_space,
                    positive_class=resolved_pos_cls,
                    explainer_name="LinearExplainer",
                    top_k=top_k,
                )
            )

        return global_meta, per_instance

    except Exception as exc:
        is_timeout = isinstance(exc, TimeoutError)
        reason = (
            str(exc)
            if is_timeout
            else f"SHAP LinearExplainer unavailable ({exc.__class__.__name__}: {exc})"
        )
        unavailable_global = {
            "status": "unavailable",
            "explainer": "LinearExplainer",
            "reason": reason,
            "timed_out": is_timeout,
            "global_importances": [],
        }
        unavailable_instances = [
            {
                "status": "unavailable",
                "explainer": "LinearExplainer",
                "reason": reason,
                "timed_out": is_timeout,
                "top_factors": [],
            }
            for _ in instance_rows_encoded
        ]
        return unavailable_global, unavailable_instances


def _slice_tree_shap_array(
    raw_sv: Any,
    *,
    pos_idx: int,
    np: Any,
) -> Any:
    """Normalize binary/multiclass SHAP arrays from `(N, D)`, `(N, D, C)`, or list outputs."""
    if isinstance(raw_sv, list):
        arr = np.asarray(raw_sv[pos_idx], dtype=float)
    else:
        arr = np.asarray(raw_sv, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, pos_idx]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _compute_tree_shap_explanations(
    *,
    task_type: str,
    model: Any,
    x_train_encoded: list[list[float]],
    encoded_to_source_feature: list[str],
    instance_rows_encoded: list[list[float]],
    positive_class: str | None = None,
    top_k: int = 6,
    max_background_rows: int | None = None,
    max_execution_seconds: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute exact interventional SHAP attributions for tree ensembles via `shap.TreeExplainer`."""
    limits = resolve_xai_limits(
        max_execution_seconds=max_execution_seconds,
        shap_max_background_rows=max_background_rows,
    )
    time_limit = limits["max_execution_seconds"]
    bg_cap = limits["shap_max_background_rows"]
    start_ts = time.perf_counter()

    try:
        if time_limit <= 0:
            raise TimeoutError(
                f"SHAP TreeExplainer skipped: execution time limit ({time_limit:.2f}s) exceeded."
            )

        np, shap = _import_shap_stack()
        if not x_train_encoded:
            raise ValueError("Empty training background matrix for SHAP TreeExplainer.")

        estimator = getattr(model, "estimator_", None)
        if estimator is None:
            raise ValueError("Tree model must be fitted before computing SHAP TreeExplainer.")

        bg_rows = x_train_encoded[:bg_cap]
        bg_np = np.asarray(bg_rows, dtype=float)

        if task_type == "classification":
            classes = list(getattr(model, "classes_", []))
            resolved_pos_cls = (
                positive_class
                if (positive_class and positive_class in classes)
                else resolve_positive_risk_class(classes)
            )
            pos_idx = classes.index(resolved_pos_cls) if resolved_pos_cls in classes else 0
            est_classes = list(getattr(estimator, "classes_", []))
            est_pos_idx = est_classes.index(pos_idx) if pos_idx in est_classes else pos_idx
            is_gbdt = estimator.__class__.__name__ == "GradientBoostingClassifier"

            if is_gbdt:
                if len(classes) != 2:
                    raise ValueError(
                        "GradientBoostingClassifier multiclass explanations are unsupported by SHAP TreeExplainer."
                    )
                explainer = shap.TreeExplainer(
                    estimator,
                    feature_perturbation="tree_path_dependent",
                    model_output="raw",
                )
                target_space = "log_odds"
                # sklearn binary GBDT decision_function computes margin for classes_[1]
                sign = 1.0 if est_pos_idx == 1 else -1.0
                bg_shap = sign * _slice_tree_shap_array(
                    explainer.shap_values(bg_np),
                    pos_idx=0,
                    np=np,
                )
                ev_arr = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
                base_value = sign * float(ev_arr[0])
            else:
                explainer = shap.TreeExplainer(
                    estimator,
                    feature_perturbation="tree_path_dependent",
                )
                target_space = "probability"
                sign = 1.0
                bg_shap = _slice_tree_shap_array(
                    explainer.shap_values(bg_np),
                    pos_idx=est_pos_idx,
                    np=np,
                )
                ev_arr = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
                base_value = float(ev_arr[est_pos_idx] if len(ev_arr) > 1 else ev_arr[0])
        else:
            resolved_pos_cls = None
            pos_idx = 0
            est_pos_idx = 0
            is_gbdt = False
            sign = 1.0
            target_space = "target_units"
            explainer = shap.TreeExplainer(
                estimator,
                feature_perturbation="tree_path_dependent",
            )
            bg_shap = _slice_tree_shap_array(
                explainer.shap_values(bg_np),
                pos_idx=0,
                np=np,
            )
            ev_arr = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
            base_value = float(ev_arr[0])

        global_importances = _aggregate_background_shap(
            bg_shap=bg_shap,
            encoded_to_source_feature=encoded_to_source_feature,
            target_phrase=_shap_target_phrase(target_space, resolved_pos_cls),
            weights=None,
        )

        global_meta = {
            "status": "ok",
            "explainer": "TreeExplainer",
            "feature_perturbation": "tree_path_dependent",
            "target_space": target_space,
            "positive_class": resolved_pos_cls,
            "base_value": round(base_value, 4),
            "background_sample_count": len(bg_rows),
            "background_capped": len(x_train_encoded) > len(bg_rows),
            "global_importances": global_importances,
        }

        if (time.perf_counter() - start_ts) > time_limit:
            raise TimeoutError(
                f"SHAP TreeExplainer exceeded execution time limit ({time_limit:.2f}s)."
            )

        if not instance_rows_encoded:
            return global_meta, []

        inst_np = np.asarray(instance_rows_encoded, dtype=float)
        if task_type == "classification" and is_gbdt:
            inst_shap = sign * _slice_tree_shap_array(
                explainer.shap_values(inst_np),
                pos_idx=0,
                np=np,
            )
            raw_outputs = [
                sign * float(val)
                for val in np.asarray(estimator.decision_function(inst_np), dtype=float).reshape(-1)
            ]
        elif task_type == "classification":
            inst_shap = _slice_tree_shap_array(
                explainer.shap_values(inst_np),
                pos_idx=est_pos_idx,
                np=np,
            )
            raw_outputs = [
                float(val)
                for val in np.asarray(estimator.predict_proba(inst_np), dtype=float)[:, est_pos_idx]
            ]
        else:
            inst_shap = _slice_tree_shap_array(
                explainer.shap_values(inst_np),
                pos_idx=0,
                np=np,
            )
            raw_outputs = [
                float(val)
                for val in np.asarray(estimator.predict(inst_np), dtype=float).reshape(-1)
            ]

        per_instance: list[dict[str, Any]] = []
        for shap_vec, raw_out in zip(inst_shap.tolist(), raw_outputs):
            per_instance.append(
                _format_shap_instance(
                    shap_row=shap_vec,
                    encoded_to_source_feature=encoded_to_source_feature,
                    raw_model_output=raw_out,
                    base_value=base_value,
                    target_space=target_space,
                    positive_class=resolved_pos_cls,
                    explainer_name="TreeExplainer",
                    top_k=top_k,
                )
            )

        return global_meta, per_instance

    except Exception as exc:
        is_timeout = isinstance(exc, TimeoutError)
        reason = (
            str(exc)
            if is_timeout
            else f"SHAP TreeExplainer unavailable ({exc.__class__.__name__}: {exc})"
        )
        unavailable_global = {
            "status": "unavailable",
            "explainer": "TreeExplainer",
            "reason": reason,
            "timed_out": is_timeout,
            "global_importances": [],
        }
        unavailable_instances = [
            {
                "status": "unavailable",
                "explainer": "TreeExplainer",
                "reason": reason,
                "timed_out": is_timeout,
                "top_factors": [],
            }
            for _ in instance_rows_encoded
        ]
        return unavailable_global, unavailable_instances


def compute_shap_explanations(
    *,
    task_type: str,
    model: Any,
    x_train_encoded: list[list[float]],
    encoded_feature_names: list[str],
    encoded_to_source_feature: list[str],
    instance_rows_encoded: list[list[float]],
    positive_class: str | None = None,
    top_k: int = 6,
    max_background_rows: int | None = None,
    max_execution_seconds: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Compute exact interventional SHAP attributions over train-split-only background data,
    dispatching between `LinearExplainer` and `TreeExplainer` by model family.
    """
    if getattr(model, "model_family", "linear") == "tree":
        return _compute_tree_shap_explanations(
            task_type=task_type,
            model=model,
            x_train_encoded=x_train_encoded,
            encoded_to_source_feature=encoded_to_source_feature,
            instance_rows_encoded=instance_rows_encoded,
            positive_class=positive_class,
            top_k=top_k,
            max_background_rows=max_background_rows,
            max_execution_seconds=max_execution_seconds,
        )

    return _compute_linear_shap_explanations(
        task_type=task_type,
        model=model,
        x_train_encoded=x_train_encoded,
        encoded_to_source_feature=encoded_to_source_feature,
        instance_rows_encoded=instance_rows_encoded,
        positive_class=positive_class,
        top_k=top_k,
        max_background_rows=max_background_rows,
        max_execution_seconds=max_execution_seconds,
    )


def _build_lime_domain_artifacts(
    *,
    preprocessor: TabularPreprocessor,
    x_train_raw: list[dict[str, Any]],
) -> tuple[
    list[str],
    list[list[float]],
    list[int],
    dict[int, list[str]],
    dict[str, dict[str, int]],
]:
    """
    Build original feature-domain training matrix (`numerical` raw imputed floats and
    `categorical` integer category indices) alongside category vocabularies so LIME
    perturbs categories without violating one-hot mutual exclusivity.
    """
    ordered_features = list(preprocessor.numerical_features) + list(
        preprocessor.categorical_features
    )
    cat_indices: list[int] = []
    categorical_names: dict[int, list[str]] = {}
    cat_to_id: dict[str, dict[str, int]] = {}

    num_set = set(preprocessor.numerical_features)
    for idx, col in enumerate(ordered_features):
        if col not in num_set:
            cat_info = preprocessor._cat_stats[col]
            cats = list(cat_info["categories"])
            # Include a clean fallback bucket for unseen categories outside top-K
            if "__OTHER__" not in cats:
                cats.append("__OTHER__")
            cat_indices.append(idx)
            categorical_names[idx] = cats
            cat_to_id[col] = {c: i for i, c in enumerate(cats)}

    domain_rows: list[list[float]] = []
    for row in x_train_raw:
        vec: list[float] = []
        for col in ordered_features:
            if col in num_set:
                parsed = try_parse_float(row.get(col))
                val = (
                    float(parsed)
                    if parsed is not None
                    else float(preprocessor._num_stats[col]["median"])
                )
                vec.append(val)
            else:
                cat_info = preprocessor._cat_stats[col]
                raw_val = row.get(col)
                s = (
                    cat_info["mode"]
                    if is_missing(raw_val)
                    else str(raw_val).strip()
                )
                mapping = cat_to_id[col]
                vec.append(float(mapping.get(s, mapping["__OTHER__"])))
        domain_rows.append(vec)

    return ordered_features, domain_rows, cat_indices, categorical_names, cat_to_id


def _encode_single_domain_row(
    *,
    raw_row: dict[str, Any],
    ordered_features: list[str],
    preprocessor: TabularPreprocessor,
    cat_to_id: dict[str, dict[str, int]],
) -> list[float]:
    num_set = set(preprocessor.numerical_features)
    vec: list[float] = []
    for col in ordered_features:
        if col in num_set:
            parsed = try_parse_float(raw_row.get(col))
            val = (
                float(parsed)
                if parsed is not None
                else float(preprocessor._num_stats[col]["median"])
            )
            vec.append(val)
        else:
            cat_info = preprocessor._cat_stats[col]
            raw_val = raw_row.get(col)
            s = cat_info["mode"] if is_missing(raw_val) else str(raw_val).strip()
            mapping = cat_to_id[col]
            vec.append(float(mapping.get(s, mapping["__OTHER__"])))
    return vec


def compute_lime_primary_explanation(
    *,
    task_type: str,
    model: Any,
    preprocessor: TabularPreprocessor,
    x_train_raw: list[dict[str, Any]],
    primary_row_raw: dict[str, Any],
    positive_class: str | None = None,
    random_seed: int = 42,
    num_samples: int | None = None,
    top_k: int = 6,
    max_background_rows: int | None = None,
    max_execution_seconds: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Compute a LIME tabular surrogate explanation strictly for the primary prediction
    in original feature domain, transforming perturbations through `preprocessor`.

    Enforces configurable execution time and background/perturbation sample limits.
    Returns `(global_lime_metadata, primary_lime_explanation)`.
    """
    limits = resolve_xai_limits(
        max_execution_seconds=max_execution_seconds,
        lime_num_samples=num_samples,
        lime_max_background_rows=max_background_rows,
    )
    time_limit = limits["max_execution_seconds"]
    effective_samples = limits["lime_num_samples"]
    bg_cap = limits["lime_max_background_rows"]
    start_ts = time.perf_counter()

    try:
        if time_limit <= 0:
            raise TimeoutError(
                f"LIME skipped: execution time limit ({time_limit:.2f}s) exceeded."
            )

        np, LimeTabularExplainer = _import_lime_stack()
        if not x_train_raw:
            raise ValueError("Empty training split for LimeTabularExplainer.")

        bg_train_raw = x_train_raw[:bg_cap]
        background_capped = len(x_train_raw) > len(bg_train_raw)

        (
            ordered_features,
            domain_rows,
            cat_indices,
            categorical_names,
            cat_to_id,
        ) = _build_lime_domain_artifacts(
            preprocessor=preprocessor,
            x_train_raw=bg_train_raw,
        )

        if (time.perf_counter() - start_ts) > time_limit:
            raise TimeoutError(
                f"LIME exceeded execution time limit ({time_limit:.2f}s) before sampling."
            )

        train_np = np.asarray(domain_rows, dtype=float)
        inst_vec = np.asarray(
            _encode_single_domain_row(
                raw_row=primary_row_raw,
                ordered_features=ordered_features,
                preprocessor=preprocessor,
                cat_to_id=cat_to_id,
            ),
            dtype=float,
        )

        num_set = set(preprocessor.numerical_features)
        idx_to_cat_list = {
            idx: categorical_names[idx] for idx in cat_indices
        }

        def _decode_domain_batch(domain_matrix: Any) -> list[dict[str, Any]]:
            arr = np.asarray(domain_matrix, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            raw_dicts: list[dict[str, Any]] = []
            for row in arr:
                d: dict[str, Any] = {}
                for j, col in enumerate(ordered_features):
                    if col in num_set:
                        d[col] = float(row[j])
                    else:
                        cats = idx_to_cat_list[j]
                        c_idx = int(round(float(row[j])))
                        c_idx = max(0, min(len(cats) - 1, c_idx))
                        d[col] = cats[c_idx]
                raw_dicts.append(d)
            return raw_dicts

        n_feats = min(top_k, len(ordered_features))

        if task_type == "classification":
            classes = list(getattr(model, "classes_", []))
            pos_cls = (
                positive_class
                if (positive_class and positive_class in classes)
                else resolve_positive_risk_class(classes)
            )
            pos_idx = classes.index(pos_cls) if pos_cls in classes else 0

            def predict_fn_cls(domain_matrix: Any) -> Any:
                raw_dicts = _decode_domain_batch(domain_matrix)
                encoded = preprocessor.transform(raw_dicts)
                proba_dicts = model.predict_proba(encoded)
                probs_arr = np.asarray(
                    [[float(p.get(c, 0.0)) for c in classes] for p in proba_dicts],
                    dtype=float,
                )
                row_sums = np.sum(probs_arr, axis=1, keepdims=True)
                return np.where(
                    row_sums > 0.0,
                    probs_arr / row_sums,
                    1.0 / max(1, len(classes)),
                )

            explainer = LimeTabularExplainer(
                training_data=train_np,
                feature_names=ordered_features,
                categorical_features=cat_indices if cat_indices else None,
                categorical_names=categorical_names if categorical_names else None,
                class_names=classes,
                mode="classification",
                discretize_continuous=False,
                random_state=random_seed,
            )
            exp = explainer.explain_instance(
                data_row=inst_vec,
                predict_fn=predict_fn_cls,
                labels=(pos_idx,),
                num_features=n_feats,
                num_samples=effective_samples,
            )
            label_key = pos_idx
        else:
            pos_cls = None

            def predict_fn_reg(domain_matrix: Any) -> Any:
                raw_dicts = _decode_domain_batch(domain_matrix)
                encoded = preprocessor.transform(raw_dicts)
                preds = model.predict(encoded)
                return np.asarray(preds, dtype=float)

            explainer = LimeTabularExplainer(
                training_data=train_np,
                feature_names=ordered_features,
                categorical_features=cat_indices if cat_indices else None,
                categorical_names=categorical_names if categorical_names else None,
                mode="regression",
                discretize_continuous=False,
                random_state=random_seed,
            )
            exp = explainer.explain_instance(
                data_row=inst_vec,
                predict_fn=predict_fn_reg,
                num_features=n_feats,
                num_samples=effective_samples,
            )
            label_key = 1

        if (time.perf_counter() - start_ts) > time_limit:
            raise TimeoutError(
                f"LIME exceeded execution time limit ({time_limit:.2f}s)."
            )

        exp_map = exp.as_map().get(label_key, [])
        exp_list = exp.as_list(label=label_key)

        raw_score = getattr(exp, "score", None)
        if isinstance(raw_score, dict):
            fidelity_r2 = raw_score.get(label_key)
        else:
            fidelity_r2 = raw_score
        fidelity_r2_val = round(float(fidelity_r2), 4) if fidelity_r2 is not None else None

        intercept_val = None
        if isinstance(getattr(exp, "intercept", None), dict) and label_key in exp.intercept:
            intercept_val = round(float(exp.intercept[label_key]), 4)

        local_pred_val = None
        local_pred_arr = getattr(exp, "local_pred", None)
        if local_pred_arr is not None and len(local_pred_arr) > 0:
            local_pred_val = round(float(local_pred_arr[0]), 4)

        space_desc = (
            f"predicted probability for '{pos_cls}'"
            if task_type == "classification" and pos_cls
            else "predicted target output"
        )

        top_factors: list[dict[str, Any]] = []
        for idx_pair, list_pair in zip(exp_map, exp_list):
            feat_idx, weight = idx_pair
            rule_text = str(list_pair[0])
            feat_name = (
                ordered_features[int(feat_idx)]
                if 0 <= int(feat_idx) < len(ordered_features)
                else rule_text
            )
            w_float = float(weight)
            if w_float > 0:
                effect = "increases_predicted_target"
                plain = f"Local surrogate indicates '{rule_text}' increases {space_desc} (+{w_float:.4f})."
            elif w_float < 0:
                effect = "decreases_predicted_target"
                plain = f"Local surrogate indicates '{rule_text}' decreases {space_desc} ({w_float:.4f})."
            else:
                effect = "neutral"
                plain = f"Local surrogate indicates '{rule_text}' has neutral effect."

            top_factors.append(
                {
                    "feature": feat_name,
                    "rule": rule_text,
                    "contribution": round(w_float, 4),
                    "effect": effect,
                    "plain_english": plain,
                }
            )

        fidelity_warning = (
            f"Low local surrogate fidelity (R²={fidelity_r2_val:.4f} < {LOW_LIME_FIDELITY_THRESHOLD:.2f}); "
            "linear LIME weights may not faithfully approximate local model behavior."
            if fidelity_r2_val is not None and fidelity_r2_val < LOW_LIME_FIDELITY_THRESHOLD
            else None
        )

        lime_meta = {
            "status": "ok",
            "explainer": "LimeTabularExplainer",
            "scope": "primary_prediction_only",
            "domain_space": "original_pre_encoded_features",
            "mode": task_type,
            "positive_class": pos_cls,
            "discretize_continuous": False,
            "num_samples": effective_samples,
            "background_sample_count": len(bg_train_raw),
            "background_capped": background_capped,
            "random_state": random_seed,
        }
        primary_lime = {
            "status": "ok",
            "explainer": "LimeTabularExplainer",
            "positive_class": pos_cls,
            "local_fidelity_r2": fidelity_r2_val,
            "fidelity_warning": fidelity_warning,
            "intercept": intercept_val,
            "local_prediction": local_pred_val,
            "num_samples": effective_samples,
            "top_factors": top_factors,
        }
        return lime_meta, primary_lime

    except Exception as exc:
        is_timeout = isinstance(exc, TimeoutError)
        reason = (
            str(exc)
            if is_timeout
            else f"LIME LimeTabularExplainer unavailable ({exc.__class__.__name__}: {exc})"
        )
        unavailable_meta = {
            "status": "unavailable",
            "explainer": "LimeTabularExplainer",
            "scope": "primary_prediction_only",
            "reason": reason,
            "timed_out": is_timeout,
        }
        unavailable_primary = {
            "status": "unavailable",
            "explainer": "LimeTabularExplainer",
            "reason": reason,
            "timed_out": is_timeout,
            "top_factors": [],
        }
        return unavailable_meta, unavailable_primary


def _average_ranks(values: list[float]) -> list[float]:
    """Compute average tie-aware ranks (1-indexed)."""
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and abs(indexed[j + 1][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_rank = ((i + 1) + (j + 1)) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman_rank_correlation(a: list[float], b: list[float]) -> float | None:
    """Compute Spearman rank correlation safely, returning None if constant or <2 items."""
    n = len(a)
    if n < 2 or len(b) != n:
        return None
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    mean_a = sum(ra) / n
    mean_b = sum(rb) / n
    num = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb))
    den_a = math.sqrt(sum((x - mean_a) ** 2 for x in ra))
    den_b = math.sqrt(sum((y - mean_b) ** 2 for y in rb))
    if den_a < 1e-12 or den_b < 1e-12:
        return None
    return round(max(-1.0, min(1.0, num / (den_a * den_b))), 4)


def _jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    union = set_a | set_b
    if not union:
        return 1.0
    return round(len(set_a & set_b) / len(union), 4)


def evaluate_explanation_stability(
    *,
    task_type: str,
    model: Any,
    preprocessor: TabularPreprocessor,
    x_train_raw: list[dict[str, Any]],
    x_train_encoded: list[list[float]],
    primary_row_raw: dict[str, Any],
    primary_row_encoded: list[float],
    positive_class: str | None = None,
    random_seed: int = 42,
    n_seeds: int = 3,
    top_k: int = 5,
    lime_num_samples: int | None = None,
    max_execution_seconds: float | None = None,
    max_background_rows: int | None = None,
) -> dict[str, Any]:
    """
    On-demand XAI stability diagnostic (never run on every default prediction):
    - Evaluates multi-seed LIME Top-k Jaccard overlap and Spearman rank correlation.
    - Evaluates SHAP background-sample sensitivity across two disjoint training subsets.
    """
    limits = resolve_xai_limits(
        max_execution_seconds=max_execution_seconds,
        shap_max_background_rows=max_background_rows,
        lime_num_samples=lime_num_samples,
    )
    time_limit = limits["max_execution_seconds"]
    capped_seeds = max(2, min(limits["stability_max_seeds"], int(n_seeds)))
    start_ts = time.perf_counter()

    ordered_features = list(preprocessor.numerical_features) + list(
        preprocessor.categorical_features
    )
    eff_k = max(1, min(int(top_k), max(1, len(ordered_features))))

    # ------------------------------------------------------------------
    # 1. Multi-seed LIME Stability
    # ------------------------------------------------------------------
    if time_limit <= 0:
        lime_stability: dict[str, Any] = {
            "status": "unavailable",
            "timed_out": True,
            "reason": f"LIME stability skipped: execution time limit ({time_limit:.2f}s) exceeded.",
        }
    elif len(x_train_raw) < 4:
        lime_stability = {
            "status": "unavailable",
            "reason": f"Insufficient training rows ({len(x_train_raw)}; minimum 4 required) for LIME stability evaluation.",
        }
    else:
        seeds = [int(random_seed) + offset for offset in range(capped_seeds)]
        per_seed_maps: list[dict[str, float]] = []
        per_seed_top: list[set[str]] = []
        fidelities: list[float] = []
        lime_failure: dict[str, Any] | None = None

        for seed_val in seeds:
            elapsed = time.perf_counter() - start_ts
            remaining = time_limit - elapsed
            if remaining <= 0:
                lime_failure = {
                    "status": "unavailable",
                    "timed_out": True,
                    "reason": f"LIME stability analysis exceeded execution time limit ({time_limit:.2f}s).",
                }
                break

            l_meta, l_prim = compute_lime_primary_explanation(
                task_type=task_type,
                model=model,
                preprocessor=preprocessor,
                x_train_raw=x_train_raw,
                primary_row_raw=primary_row_raw,
                positive_class=positive_class,
                random_seed=seed_val,
                num_samples=limits["lime_num_samples"],
                top_k=max(1, len(ordered_features)),
                max_background_rows=limits["lime_max_background_rows"],
                max_execution_seconds=remaining,
            )
            if l_meta.get("status") != "ok":
                lime_failure = {
                    "status": "unavailable",
                    "timed_out": bool(l_meta.get("timed_out", False)),
                    "reason": l_meta.get("reason", "LIME execution failed during stability check."),
                }
                break

            if l_prim.get("local_fidelity_r2") is not None:
                fidelities.append(float(l_prim["local_fidelity_r2"]))

            weights_map = {
                str(f["feature"]): abs(float(f["contribution"]))
                for f in (l_prim.get("top_factors") or [])
            }
            ranked_feats = sorted(
                weights_map.items(), key=lambda kv: kv[1], reverse=True
            )
            per_seed_maps.append(
                {feat: weights_map.get(feat, 0.0) for feat in ordered_features}
            )
            per_seed_top.append({feat for feat, _ in ranked_feats[:eff_k]})

        if lime_failure is not None:
            lime_stability = lime_failure
        else:
            jaccards: list[float] = []
            spearmans: list[float] = []
            for i, j in itertools.combinations(range(len(seeds)), 2):
                jaccards.append(_jaccard_similarity(per_seed_top[i], per_seed_top[j]))
                vec_i = [per_seed_maps[i][feat] for feat in ordered_features]
                vec_j = [per_seed_maps[j][feat] for feat in ordered_features]
                corr = _spearman_rank_correlation(vec_i, vec_j)
                if corr is not None:
                    spearmans.append(corr)

            consensus_feats = sorted(
                set.intersection(*per_seed_top) if per_seed_top else set()
            )
            mean_fid = round(sum(fidelities) / len(fidelities), 4) if fidelities else None
            min_fid = round(min(fidelities), 4) if fidelities else None
            lime_stability = {
                "status": "ok",
                "seeds_tested": seeds,
                "num_samples_per_run": limits["lime_num_samples"],
                "top_k": eff_k,
                "mean_top_k_jaccard": (
                    round(sum(jaccards) / len(jaccards), 4) if jaccards else None
                ),
                "mean_spearman_rank_correlation": (
                    round(sum(spearmans) / len(spearmans), 4) if spearmans else None
                ),
                "rank_correlation_note": (
                    None
                    if spearmans
                    else "Spearman correlation requires >= 2 non-constant feature rankings."
                ),
                "consensus_top_features": consensus_feats,
                "mean_fidelity_r2": mean_fid,
                "min_fidelity_r2": min_fid,
                "low_fidelity_warning": bool(
                    min_fid is not None and min_fid < LOW_LIME_FIDELITY_THRESHOLD
                ),
            }

    # ------------------------------------------------------------------
    # 2. SHAP Background-Sample Sensitivity
    # ------------------------------------------------------------------
    elapsed = time.perf_counter() - start_ts
    remaining = time_limit - elapsed
    if remaining <= 0:
        shap_stability: dict[str, Any] = {
            "status": "unavailable",
            "timed_out": True,
            "reason": f"SHAP background sensitivity skipped: execution time limit ({time_limit:.2f}s) exceeded.",
        }
    elif len(x_train_encoded) < 10:
        shap_stability = {
            "status": "unavailable",
            "reason": f"Insufficient training rows ({len(x_train_encoded)}; minimum 10 required) for distinct SHAP background subsets.",
        }
    else:
        bg_subset_limit = min(len(x_train_encoded), limits["shap_max_background_rows"] * 2)
        bg_pool = x_train_encoded[:bg_subset_limit]
        bg_a = bg_pool[::2]
        bg_b = bg_pool[1::2]

        g_a, i_a = compute_shap_explanations(
            task_type=task_type,
            model=model,
            x_train_encoded=bg_a,
            encoded_feature_names=preprocessor.encoded_feature_names,
            encoded_to_source_feature=preprocessor.encoded_to_source_feature,
            instance_rows_encoded=[primary_row_encoded],
            positive_class=positive_class,
            top_k=max(1, len(ordered_features)),
            max_background_rows=limits["shap_max_background_rows"],
            max_execution_seconds=remaining,
        )
        rem_b = time_limit - (time.perf_counter() - start_ts)
        if g_a.get("status") != "ok":
            shap_stability = {
                "status": "unavailable",
                "explainer": g_a.get("explainer"),
                "timed_out": bool(g_a.get("timed_out", False)),
                "reason": g_a.get("reason", "SHAP unavailable for stability evaluation."),
            }
        elif rem_b <= 0:
            shap_stability = {
                "status": "unavailable",
                "explainer": g_a.get("explainer"),
                "timed_out": True,
                "reason": f"SHAP background sensitivity exceeded execution time limit ({time_limit:.2f}s).",
            }
        else:
            g_b, i_b = compute_shap_explanations(
                task_type=task_type,
                model=model,
                x_train_encoded=bg_b,
                encoded_feature_names=preprocessor.encoded_feature_names,
                encoded_to_source_feature=preprocessor.encoded_to_source_feature,
                instance_rows_encoded=[primary_row_encoded],
                positive_class=positive_class,
                top_k=max(1, len(ordered_features)),
                max_background_rows=limits["shap_max_background_rows"],
                max_execution_seconds=rem_b,
            )
            if g_b.get("status") != "ok":
                shap_stability = {
                    "status": "unavailable",
                    "explainer": g_b.get("explainer"),
                    "timed_out": bool(g_b.get("timed_out", False)),
                    "reason": g_b.get("reason", "SHAP secondary background subset unavailable."),
                }
            else:
                imp_a = {
                    str(x["feature"]): float(x.get("mean_abs_shap", x.get("importance", 0.0)))
                    for x in (g_a.get("global_importances") or [])
                }
                imp_b = {
                    str(x["feature"]): float(x.get("mean_abs_shap", x.get("importance", 0.0)))
                    for x in (g_b.get("global_importances") or [])
                }
                feats = sorted(set(imp_a.keys()) | set(imp_b.keys()))
                top_a = {
                    f for f, _ in sorted(imp_a.items(), key=lambda kv: kv[1], reverse=True)[:eff_k]
                }
                top_b = {
                    f for f, _ in sorted(imp_b.items(), key=lambda kv: kv[1], reverse=True)[:eff_k]
                }
                global_jaccard = _jaccard_similarity(top_a, top_b)
                global_spearman = _spearman_rank_correlation(
                    [imp_a.get(f, 0.0) for f in feats],
                    [imp_b.get(f, 0.0) for f in feats],
                )

                local_spearman: float | None = None
                if i_a and i_b and i_a[0].get("status") == "ok" and i_b[0].get("status") == "ok":
                    loc_a = {str(x["feature"]): abs(float(x["contribution"])) for x in (i_a[0].get("top_factors") or [])}
                    loc_b = {str(x["feature"]): abs(float(x["contribution"])) for x in (i_b[0].get("top_factors") or [])}
                    local_spearman = _spearman_rank_correlation(
                        [loc_a.get(f, 0.0) for f in feats],
                        [loc_b.get(f, 0.0) for f in feats],
                    )

                explainer_name = g_a.get("explainer", "Unknown")
                shap_stability = {
                    "status": "ok",
                    "explainer": explainer_name,
                    "background_a_rows": len(bg_a),
                    "background_b_rows": len(bg_b),
                    "top_k": eff_k,
                    "global_top_k_jaccard": global_jaccard,
                    "global_spearman_rank_correlation": global_spearman,
                    "local_spearman_rank_correlation": local_spearman,
                    "note": (
                        "TreeExplainer uses tree_path_dependent Shapley attribution so local instance values are invariant to background slicing, while global mean(|SHAP|) rankings reflect background sample variance."
                        if explainer_name == "TreeExplainer"
                        else "LinearExplainer baseline expectations depend directly on interventional training background samples; metrics measure global and local ranking agreement across disjoint background halves."
                    ),
                }

    return {
        "lime_stability": lime_stability,
        "shap_stability": shap_stability,
        "limits_applied": {
            "max_execution_seconds": time_limit,
            "shap_max_background_rows": limits["shap_max_background_rows"],
            "lime_num_samples": limits["lime_num_samples"],
            "lime_max_background_rows": limits["lime_max_background_rows"],
            "stability_seeds_cap": limits["stability_max_seeds"],
        },
        "elapsed_ms": round((time.perf_counter() - start_ts) * 1000.0, 2),
    }
