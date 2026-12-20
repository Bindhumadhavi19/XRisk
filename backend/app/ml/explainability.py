"""
Model explainability and transparent limitation reporting.

Computes global feature importances and per-sample linear feature
contributions from standardized model weights, accompanied by explicit
methodological disclaimers noting that feature importance reflects
associative patterns in the model and does NOT establish causation.
"""

from typing import Any

EXPLANATION_LIMITATIONS = [
    "Feature importance reflects associative weight magnitudes learned by the baseline model on the provided dataset and does NOT prove causation.",
    "Correlated or collinear features can share or shift importance weights between one another.",
    "Explanations are conditioned on the training split of the uploaded dataset and may not generalize outside its distribution.",
    "Predicted class probabilities represent uncalibrated or baseline linear logit estimates and must not be interpreted as guaranteed certainty.",
]


def build_global_explanation(
    encoded_feature_names: list[str],
    encoded_to_source_feature: list[str],
    feature_weights: list[float],
) -> dict[str, Any]:
    """
    Aggregate standardized model weights into normalized global feature
    importances per original input feature, plus plain-language explanations.
    """
    source_importance_raw: dict[str, float] = {}
    source_signed_sum: dict[str, float] = {}
    source_counts: dict[str, int] = {}

    for _enc_name, src_name, weight in zip(
        encoded_feature_names, encoded_to_source_feature, feature_weights
    ):
        abs_w = abs(float(weight))
        source_importance_raw[src_name] = (
            source_importance_raw.get(src_name, 0.0) + abs_w
        )
        source_signed_sum[src_name] = source_signed_sum.get(src_name, 0.0) + float(
            weight
        )
        source_counts[src_name] = source_counts.get(src_name, 0) + 1

    total_abs = sum(source_importance_raw.values()) or 1.0

    feature_importances: list[dict[str, Any]] = []
    for src_name, raw_imp in sorted(
        source_importance_raw.items(), key=lambda kv: kv[1], reverse=True
    ):
        norm_imp = raw_imp / total_abs
        signed = source_signed_sum[src_name]
        if source_counts[src_name] > 1:
            direction = "categorical_group"
            plain_desc = (
                f"Categorical feature '{src_name}' accounts for {norm_imp * 100:.1f}% of "
                f"standardized weight magnitude across its encoded levels."
            )
        elif signed > 1e-9:
            direction = "positive"
            plain_desc = (
                f"Higher standardized values of '{src_name}' are associated with an increase "
                f"in the predicted target ({norm_imp * 100:.1f}% relative importance)."
            )
        elif signed < -1e-9:
            direction = "negative"
            plain_desc = (
                f"Higher standardized values of '{src_name}' are associated with a decrease "
                f"in the predicted target ({norm_imp * 100:.1f}% relative importance)."
            )
        else:
            direction = "neutral"
            plain_desc = f"'{src_name}' has near-zero linear association with the target."

        feature_importances.append(
            {
                "feature": src_name,
                "importance": round(norm_imp, 4),
                "signed_weight": round(signed, 4),
                "direction": direction,
                "plain_english": plain_desc,
            }
        )

    top_names = [fi["feature"] for fi in feature_importances[:3]]
    summary_text = (
        f"Across the training split, the strongest statistical associations with the target are driven by "
        f"{', '.join(top_names)}. These weights reflect linear contribution within the fitted model rather than causal mechanisms."
        if top_names
        else "No active feature weights were computed."
    )

    return {
        "method": "standardized_model_coefficients",
        "plain_language_summary": summary_text,
        "causal_disclaimer": (
            "Feature importances measure statistical association within the fitted "
            "model and must not be interpreted as causal effects."
        ),
        "limitations": list(EXPLANATION_LIMITATIONS),
        "feature_importances": feature_importances,
    }


def build_tree_global_explanation(
    encoded_feature_names: list[str],
    encoded_to_source_feature: list[str],
    feature_importances: list[float],
    model_name: str = "Tree Ensemble",
) -> dict[str, Any]:
    """
    Aggregate non-negative tree impurity feature importances back to original input
    features without fabricating signed linear coefficients.
    """
    source_importance_raw: dict[str, float] = {}
    for _enc_name, src_name, imp in zip(
        encoded_feature_names, encoded_to_source_feature, feature_importances
    ):
        source_importance_raw[src_name] = (
            source_importance_raw.get(src_name, 0.0) + max(0.0, float(imp))
        )

    total_imp = sum(source_importance_raw.values()) or 1.0
    aggregated: list[dict[str, Any]] = []
    for src_name, raw_imp in sorted(
        source_importance_raw.items(), key=lambda kv: kv[1], reverse=True
    ):
        norm_imp = raw_imp / total_imp
        aggregated.append(
            {
                "feature": src_name,
                "importance": round(norm_imp, 4),
                "signed_weight": None,
                "direction": "non_linear",
                "plain_english": (
                    f"Feature '{src_name}' contributes {norm_imp * 100:.1f}% of tree-split "
                    f"impurity reduction in {model_name} (non-directional importance; "
                    "use SHAP or LIME for positive/negative directional effects)."
                ),
            }
        )

    top_names = [fi["feature"] for fi in aggregated[:3]]
    summary_text = (
        f"Across the training split, {model_name} relies most heavily on {', '.join(top_names)} "
        "based on split impurity reduction. Tree importances are unsigned/non-directional; "
        "inspect SHAP or LIME tabs for signed instance-level impact."
        if top_names
        else "No active tree feature importances were computed."
    )

    tree_limitations = [
        "Tree impurity importances measure overall split usefulness (non-directional) and must NOT be interpreted as causal or monotonic linear weights.",
        EXPLANATION_LIMITATIONS[1],
        EXPLANATION_LIMITATIONS[2],
    ]

    return {
        "method": "tree_feature_importance",
        "plain_language_summary": summary_text,
        "causal_disclaimer": (
            "Tree feature importances summarize split impurity reduction within the fitted "
            "ensemble and do not establish causation or linear direction."
        ),
        "limitations": tree_limitations,
        "feature_importances": aggregated,
    }


def explain_single_prediction(
    encoded_row: list[float],
    encoded_feature_names: list[str],
    encoded_to_source_feature: list[str],
    feature_weights: list[float],
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """
    Compute top local feature contributions (`weight_j * standardized_x_j`)
    for a single predicted instance, aggregated by original input feature.
    """
    contributions_by_feature: dict[str, float] = {}
    for x_j, src_name, w_j in zip(
        encoded_row, encoded_to_source_feature, feature_weights
    ):
        contrib = float(w_j) * float(x_j)
        contributions_by_feature[src_name] = (
            contributions_by_feature.get(src_name, 0.0) + contrib
        )

    ranked = sorted(
        contributions_by_feature.items(),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:top_k]

    return [
        {
            "feature": feat,
            "contribution": round(val, 4),
            "effect": (
                "increases_predicted_target"
                if val > 0
                else ("decreases_predicted_target" if val < 0 else "neutral")
            ),
        }
        for feat, val in ranked
    ]
