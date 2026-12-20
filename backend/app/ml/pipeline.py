"""
End-to-end tabular ML workflow for XRisk.

Coordinates dataset validation, leakage-free train/test splitting,
train-only feature preprocessing, baseline model training, holdout evaluation,
new-record inference, 4-level semantic risk categorization, exploratory data
analysis (EDA), and explainable prediction generation.
"""

from typing import Any

from app.errors.exceptions import ValidationAPIError
from app.ml.dataset import (
    parse_csv_bytes,
    parse_csv_text,
    split_train_test,
    validate_and_prepare_dataset,
)
from app.ml.evaluation import (
    assess_sample_and_imbalance_warnings,
    build_classification_diagnostics,
    build_regression_diagnostics,
    compute_split_conformal_regression_uncertainty,
    evaluate_classification,
    evaluate_regression,
    format_conformal_interval_for_prediction,
)
from app.ml.advanced_explainability import (
    compute_lime_primary_explanation,
    compute_shap_explanations,
    evaluate_explanation_stability,
)
from app.ml.explainability import (
    build_global_explanation,
    build_tree_global_explanation,
    explain_single_prediction,
)
from app.ml.models import create_model
from app.ml.preprocessing import TabularPreprocessor
from app.ml.provenance import (
    build_prediction_provenance,
    compute_dataset_sha256,
    compute_split_fingerprint,
)
from app.ml.risk_mapping import (
    build_dataset_exploration,
    classify_prediction_risk,
    resolve_positive_risk_class,
)

MAX_RETURNED_PREDICTIONS = 100


def run_tabular_risk_pipeline(
    *,
    target_column: str,
    csv_bytes: bytes | None = None,
    csv_text: str | None = None,
    filename: str = "dataset.csv",
    dataset_id: str | None = None,
    task_type: str = "auto",
    model_type: str | None = None,
    test_size: float = 0.2,
    random_seed: int = 42,
    max_predictions: int = 25,
    input_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Execute the complete leakage-free tabular training, holdout evaluation,
    new-record inference (when `input_record` is provided), 4-color risk
    categorization, and explanation workflow.
    """
    if csv_bytes is not None:
        headers, rows = parse_csv_bytes(csv_bytes, filename=filename)
    elif csv_text is not None:
        headers, rows = parse_csv_text(csv_text)
    else:
        raise ValidationAPIError(
            "A CSV dataset file or csv_text payload is required.",
            details={"dataset": "Provide a CSV file upload or csv_text string."},
        )

    dataset_sha256 = compute_dataset_sha256(csv_bytes=csv_bytes, csv_text=csv_text)

    if not (1 <= max_predictions <= MAX_RETURNED_PREDICTIONS):
        raise ValidationAPIError(
            f"max_predictions must be between 1 and {MAX_RETURNED_PREDICTIONS}.",
            details={"max_predictions": max_predictions},
        )

    # 1. Validate dataset & infer or verify task type
    feature_columns, valid_rows, targets, resolved_task_type = (
        validate_and_prepare_dataset(
            headers=headers,
            rows=rows,
            target_column=target_column,
            requested_task_type=task_type,
        )
    )

    # 2. Split into train and test sets BEFORE fitting preprocessing (prevents data leakage)
    x_train_raw, x_test_raw, y_train, y_test, train_indices, test_indices = (
        split_train_test(
            feature_rows=valid_rows,
            targets=targets,
            task_type=resolved_task_type,
            test_size=test_size,
            random_seed=random_seed,
        )
    )
    split_fingerprint = compute_split_fingerprint(
        train_indices=train_indices,
        test_indices=test_indices,
        feature_columns=feature_columns,
        random_seed=random_seed,
    )

    # 3. Fit preprocessing on training split ONLY, then transform train and test splits
    preprocessor = TabularPreprocessor()
    x_train = preprocessor.fit_transform(x_train_raw, feature_columns)
    x_test = preprocessor.transform(x_test_raw)

    # 4. Compute Exploratory Data Analysis (EDA) summaries
    dataset_exploration = build_dataset_exploration(
        headers=headers,
        rows=rows,
        numerical_features=preprocessor.numerical_features,
        categorical_features=preprocessor.categorical_features,
        target_column=target_column.strip(),
    )

    # 5. Instantiate and fit requested estimator (defaults to baseline linear model)
    predictions_output: list[dict[str, Any]] = []
    primary_prediction: dict[str, Any] | None = None
    risk_counts: dict[str, int] = {
        "NO RISK": 0,
        "LOW RISK": 0,
        "MODERATE RISK": 0,
        "HIGH RISK": 0,
    }

    primary_encoded_row: list[float] | None = None
    primary_raw_row: dict[str, Any] | None = None
    active_model = create_model(
        task_type=resolved_task_type,
        model_type=model_type,
        random_state=random_seed,
    )
    model_family = getattr(active_model, "model_family", "linear")
    is_linear_model = model_family == "linear"
    feature_weights: list[float] = []
    pos_risk_class_for_xai: str | None = None

    def _local_linear_factors(enc_row: list[float]) -> list[dict[str, Any]]:
        if not is_linear_model:
            return []
        return explain_single_prediction(
            encoded_row=enc_row,
            encoded_feature_names=preprocessor.encoded_feature_names,
            encoded_to_source_feature=preprocessor.encoded_to_source_feature,
            feature_weights=feature_weights,
        )

    if resolved_task_type == "classification":
        clf = active_model
        clf.fit(x_train, y_train)
        y_pred_cls = clf.predict(x_test)
        y_proba_cls = clf.predict_proba(x_test)
        pos_risk_class = resolve_positive_risk_class(list(clf.classes_))
        pos_risk_class_for_xai = pos_risk_class
        metrics = evaluate_classification(
            y_test, y_pred_cls, y_proba_cls, positive_class=pos_risk_class
        )
        evaluation_details = build_classification_diagnostics(
            y_test,
            y_pred_cls,
            classes=list(clf.classes_),
            y_proba=y_proba_cls,
            positive_class=pos_risk_class,
        )
        if is_linear_model:
            feature_weights = clf.get_feature_weights()
        model_info: dict[str, Any] = {
            "name": clf.model_name,
            "family": model_family,
            "task_type": "classification",
            "classes": list(clf.classes_),
        }

        for idx, (row_idx, actual, pred, prob_map, enc_row) in enumerate(
            zip(test_indices, y_test, y_pred_cls, y_proba_cls, x_test)
        ):
            risk_info = classify_prediction_risk(
                task_type="classification",
                predicted_output=pred,
                probabilities=prob_map,
                classes=list(clf.classes_),
                dataset_id=dataset_id,
                target_column=target_column.strip(),
            )
            if risk_info.get("is_mapped") and risk_info.get("category") in risk_counts:
                risk_counts[risk_info["category"]] += 1

            if idx >= max_predictions:
                continue
            predictions_output.append(
                {
                    "row_index": row_idx,
                    "predicted_class": pred,
                    "actual_class": actual,
                    "probabilities": prob_map,
                    "risk_assessment": risk_info,
                    "top_factors": _local_linear_factors(enc_row),
                }
            )

        # Apply already-trained model to custom new record if provided (never used in training/eval)
        if isinstance(input_record, dict) and input_record:
            clean_rec = {col: input_record.get(col, "") for col in feature_columns}
            enc_custom = preprocessor.transform([clean_rec])[0]
            custom_pred = clf.predict([enc_custom])[0]
            custom_prob = clf.predict_proba([enc_custom])[0]
            custom_risk = classify_prediction_risk(
                task_type="classification",
                predicted_output=custom_pred,
                probabilities=custom_prob,
                classes=list(clf.classes_),
                dataset_id=dataset_id,
                target_column=target_column.strip(),
            )
            primary_encoded_row = list(enc_custom)
            primary_raw_row = clean_rec
            primary_prediction = {
                "mode": "custom_new_record",
                "input_features": clean_rec,
                "predicted_class": custom_pred,
                "probabilities": custom_prob,
                "risk_assessment": custom_risk,
                "top_factors": _local_linear_factors(enc_custom),
            }
        elif predictions_output:
            first_p = predictions_output[0]
            primary_encoded_row = list(x_test[0])
            primary_raw_row = dict(x_test_raw[0])
            primary_prediction = {
                "mode": "holdout_test_sample",
                "row_index": first_p["row_index"],
                "predicted_class": first_p["predicted_class"],
                "actual_class": first_p["actual_class"],
                "probabilities": first_p["probabilities"],
                "risk_assessment": first_p["risk_assessment"],
                "top_factors": first_p["top_factors"],
            }
    else:
        reg = active_model
        y_train_num = [float(y) for y in y_train]
        y_test_num = [float(y) for y in y_test]
        reg.fit(x_train, y_train_num)
        y_pred_reg = reg.predict(x_test)
        metrics = evaluate_regression(y_test_num, y_pred_reg)
        evaluation_details = build_regression_diagnostics(y_test_num, y_pred_reg)
        if is_linear_model:
            feature_weights = reg.get_feature_weights()
        model_info = {
            "name": reg.model_name,
            "family": model_family,
            "task_type": "regression",
        }

        conformal_uncertainty = compute_split_conformal_regression_uncertainty(
            x_train_raw=x_train_raw,
            y_train=y_train_num,
            feature_columns=feature_columns,
            model_type=model_type,
            random_seed=random_seed,
            y_test=y_test_num,
            y_pred_test=y_pred_reg,
        )
        evaluation_details["conformal_uncertainty"] = conformal_uncertainty

        for idx, (row_idx, actual, pred, enc_row) in enumerate(
            zip(test_indices, y_test_num, y_pred_reg, x_test)
        ):
            risk_info = classify_prediction_risk(
                task_type="regression",
                predicted_output=pred,
                dataset_id=dataset_id,
                target_column=target_column.strip(),
            )
            if risk_info.get("is_mapped") and risk_info.get("category") in risk_counts:
                risk_counts[risk_info["category"]] += 1

            if idx >= max_predictions:
                continue
            predictions_output.append(
                {
                    "row_index": row_idx,
                    "predicted_value": pred,
                    "actual_value": round(float(actual), 4),
                    "residual": round(float(actual) - float(pred), 4),
                    "risk_assessment": risk_info,
                    "prediction_interval": format_conformal_interval_for_prediction(
                        pred, conformal_uncertainty
                    ),
                    "top_factors": _local_linear_factors(enc_row),
                }
            )

        if isinstance(input_record, dict) and input_record:
            clean_rec = {col: input_record.get(col, "") for col in feature_columns}
            enc_custom = preprocessor.transform([clean_rec])[0]
            custom_pred_val = reg.predict([enc_custom])[0]
            custom_risk = classify_prediction_risk(
                task_type="regression",
                predicted_output=custom_pred_val,
                dataset_id=dataset_id,
                target_column=target_column.strip(),
            )
            primary_encoded_row = list(enc_custom)
            primary_raw_row = clean_rec
            primary_prediction = {
                "mode": "custom_new_record",
                "input_features": clean_rec,
                "predicted_value": custom_pred_val,
                "risk_assessment": custom_risk,
                "prediction_interval": format_conformal_interval_for_prediction(
                    custom_pred_val, conformal_uncertainty
                ),
                "top_factors": _local_linear_factors(enc_custom),
            }
        elif predictions_output:
            first_p = predictions_output[0]
            primary_encoded_row = list(x_test[0])
            primary_raw_row = dict(x_test_raw[0])
            primary_prediction = {
                "mode": "holdout_test_sample",
                "row_index": first_p["row_index"],
                "predicted_value": first_p["predicted_value"],
                "actual_value": first_p["actual_value"],
                "residual": first_p["residual"],
                "risk_assessment": first_p["risk_assessment"],
                "prediction_interval": first_p["prediction_interval"],
                "top_factors": first_p["top_factors"],
            }

    if is_linear_model:
        explanation = build_global_explanation(
            encoded_feature_names=preprocessor.encoded_feature_names,
            encoded_to_source_feature=preprocessor.encoded_to_source_feature,
            feature_weights=feature_weights,
        )
        baseline_method_id = "standardized_model_coefficients"
    else:
        explanation = build_tree_global_explanation(
            encoded_feature_names=preprocessor.encoded_feature_names,
            encoded_to_source_feature=preprocessor.encoded_to_source_feature,
            feature_importances=active_model.get_feature_importances(),
            model_name=active_model.model_name,
        )
        baseline_method_id = "tree_feature_importance"

    # Phase 6B: Compute SHAP (LinearExplainer) & primary-only LIME (LimeTabularExplainer)
    # Preserves existing coefficient-based explanations cleanly and never mutates predictions.
    holdout_encoded_rows = list(x_test[: len(predictions_output)])
    shap_instance_inputs = (
        [primary_encoded_row] if primary_encoded_row is not None else []
    ) + holdout_encoded_rows

    shap_global_meta, shap_instance_results = compute_shap_explanations(
        task_type=resolved_task_type,
        model=active_model,
        x_train_encoded=x_train,
        encoded_feature_names=preprocessor.encoded_feature_names,
        encoded_to_source_feature=preprocessor.encoded_to_source_feature,
        instance_rows_encoded=shap_instance_inputs,
        positive_class=pos_risk_class_for_xai,
    )

    shap_offset = 0
    if primary_prediction is not None and primary_encoded_row is not None and shap_instance_results:
        primary_prediction["shap_explanation"] = shap_instance_results[0]
        shap_offset = 1
    for p_item, s_item in zip(predictions_output, shap_instance_results[shap_offset:]):
        p_item["shap_explanation"] = s_item

    explanation["shap"] = shap_global_meta

    if primary_prediction is not None and primary_raw_row is not None:
        lime_meta, lime_primary = compute_lime_primary_explanation(
            task_type=resolved_task_type,
            model=active_model,
            preprocessor=preprocessor,
            x_train_raw=x_train_raw,
            primary_row_raw=primary_raw_row,
            positive_class=pos_risk_class_for_xai,
            random_seed=random_seed,
        )
        primary_prediction["lime_explanation"] = lime_primary
        explanation["lime"] = lime_meta
    else:
        explanation["lime"] = {
            "status": "unavailable",
            "explainer": "LimeTabularExplainer",
            "scope": "primary_prediction_only",
            "reason": "No primary prediction instance available for LIME explanation.",
        }

    available_methods = [baseline_method_id]
    if shap_global_meta.get("status") == "ok":
        shap_method_id = (
            "shap_linear_explainer"
            if shap_global_meta.get("explainer") == "LinearExplainer"
            else "shap_tree_explainer"
        )
        available_methods.append(shap_method_id)
    if explanation["lime"].get("status") == "ok":
        available_methods.append("lime_tabular")
    explanation["available_methods"] = available_methods

    reliability_warnings = assess_sample_and_imbalance_warnings(
        task_type=resolved_task_type,
        total_valid_rows=len(valid_rows),
        train_rows=len(x_train_raw),
        test_rows=len(x_test_raw),
        y_train=y_train,
        y_test=y_test,
    )
    evaluation_details["reliability_warnings"] = reliability_warnings
    evaluation_details["small_sample_warning"] = any(
        w.get("code") == "SMALL_SAMPLE_WARNING" for w in reliability_warnings
    )

    evaluation_details["risk_distribution"] = {
        **risk_counts,
        "NO_RISK": risk_counts.get("NO RISK", 0),
        "LOW_RISK": risk_counts.get("LOW RISK", 0),
        "MODERATE_RISK": risk_counts.get("MODERATE RISK", 0),
        "HIGH_RISK": risk_counts.get("HIGH RISK", 0),
    }

    provenance = build_prediction_provenance(
        dataset_sha256=dataset_sha256,
        random_seed=random_seed,
        test_size=test_size,
        split_fingerprint=split_fingerprint,
        task_type=resolved_task_type,
        train_rows=len(x_train_raw),
        test_rows=len(x_test_raw),
        total_valid_rows=len(valid_rows),
        preprocessor=preprocessor,
        model=active_model,
        requested_model_type=model_type,
    )

    return {
        "task_type": resolved_task_type,
        "target_column": target_column.strip(),
        "dataset_summary": {
            "total_valid_rows": len(valid_rows),
            "train_rows": len(x_train_raw),
            "test_rows": len(x_test_raw),
            "feature_count": len(preprocessor.numerical_features)
            + len(preprocessor.categorical_features),
        },
        "preprocessing": preprocessor.summary(),
        "model": model_info,
        "metrics": metrics,
        "evaluation_details": evaluation_details,
        "dataset_exploration": dataset_exploration,
        "explanation": explanation,
        "primary_prediction": primary_prediction,
        "predictions": predictions_output,
        "provenance": provenance,
    }


def run_explainability_stability_diagnostic(
    *,
    target_column: str,
    csv_bytes: bytes | None = None,
    csv_text: str | None = None,
    filename: str = "dataset.csv",
    task_type: str = "auto",
    model_type: str | None = None,
    test_size: float = 0.2,
    random_seed: int = 42,
    input_record: dict[str, Any] | None = None,
    n_seeds: int = 3,
    top_k: int = 5,
    lime_num_samples: int | None = None,
    max_execution_seconds: float | None = None,
) -> dict[str, Any]:
    """
    On-demand XAI stability diagnostic (never run automatically on standard predictions).

    Evaluates LIME multi-seed overlap/rank stability and SHAP background sensitivity
    strictly within bounded time and sample guardrails, without returning or storing raw row PII.
    """
    if csv_bytes is not None:
        headers, rows = parse_csv_bytes(csv_bytes, filename=filename)
    elif csv_text is not None:
        headers, rows = parse_csv_text(csv_text)
    else:
        raise ValidationAPIError(
            "A CSV dataset file or csv_text payload is required.",
            details={"dataset": "Provide a CSV file upload or csv_text string."},
        )

    feature_columns, valid_rows, targets, resolved_task_type = (
        validate_and_prepare_dataset(
            headers=headers,
            rows=rows,
            target_column=target_column,
            requested_task_type=task_type,
        )
    )
    x_train_raw, x_test_raw, y_train, _y_test, _tr_idx, _te_idx = split_train_test(
        feature_rows=valid_rows,
        targets=targets,
        task_type=resolved_task_type,
        test_size=test_size,
        random_seed=random_seed,
    )

    preprocessor = TabularPreprocessor()
    x_train_encoded = preprocessor.fit_transform(x_train_raw, feature_columns)

    active_model = create_model(
        task_type=resolved_task_type,
        model_type=model_type,
        random_state=random_seed,
    )
    pos_class: str | None = None
    if resolved_task_type == "classification":
        active_model.fit(x_train_encoded, y_train)
        pos_class = resolve_positive_risk_class(list(active_model.classes_))
    else:
        active_model.fit(x_train_encoded, [float(y) for y in y_train])

    if isinstance(input_record, dict) and input_record:
        primary_raw = {col: input_record.get(col, "") for col in feature_columns}
    else:
        primary_raw = dict(x_test_raw[0])
    primary_encoded = preprocessor.transform([primary_raw])[0]

    stability = evaluate_explanation_stability(
        task_type=resolved_task_type,
        model=active_model,
        preprocessor=preprocessor,
        x_train_raw=x_train_raw,
        x_train_encoded=x_train_encoded,
        primary_row_raw=primary_raw,
        primary_row_encoded=primary_encoded,
        positive_class=pos_class,
        random_seed=random_seed,
        n_seeds=n_seeds,
        top_k=top_k,
        lime_num_samples=lime_num_samples,
        max_execution_seconds=max_execution_seconds,
    )

    return {
        "task_type": resolved_task_type,
        "target_column": target_column.strip(),
        "dataset_sha256": compute_dataset_sha256(csv_bytes=csv_bytes, csv_text=csv_text),
        "model": {
            "name": active_model.model_name,
            "family": getattr(active_model, "model_family", "linear"),
            "task_type": resolved_task_type,
        },
        **stability,
    }
