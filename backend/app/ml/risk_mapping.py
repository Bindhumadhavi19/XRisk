"""
Configurable, dataset-aware Risk Categorization and Exploratory Data Analysis (EDA) helpers.

Implements the 4-level semantic risk system required by XRisk:
- NO RISK       -> GREEN
- LOW RISK      -> YELLOW
- MODERATE RISK -> ORANGE
- HIGH RISK     -> RED

Key principles:
1. Risk categories are only assigned when a valid, documented class mapping,
   calibrated probability band on a binary risk target, or explicit dataset-specific
   threshold is defined.
2. When a target variable does not represent a mapped risk construct (e.g., an
   arbitrary user-uploaded regression target without thresholds), `is_mapped` is False
   and the raw model prediction is reported without inventing arbitrary thresholds.
"""

import math
from typing import Any

from app.ml.dataset import is_missing, try_parse_float

RISK_LEVEL_SPECS: dict[str, dict[str, str]] = {
    "NO_RISK": {
        "category": "NO RISK",
        "code": "NO_RISK",
        "color": "green",
        "hex": "#15803d",
    },
    "LOW_RISK": {
        "category": "LOW RISK",
        "code": "LOW_RISK",
        "color": "yellow",
        "hex": "#a16207",
    },
    "MODERATE_RISK": {
        "category": "MODERATE RISK",
        "code": "MODERATE_RISK",
        "color": "orange",
        "hex": "#c2410c",
    },
    "HIGH_RISK": {
        "category": "HIGH RISK",
        "code": "HIGH_RISK",
        "color": "red",
        "hex": "#b91c1c",
    },
}

# Explicit semantic label vocabulary for classification targets
_HIGH_RISK_LABELS = {
    "high",
    "high_risk",
    "critical",
    "severe",
    "elevated",
    "alert",
    "intrusion",
    "failure",
    "failure_imminent",
    "imminent_failure",
    "delayed",
    "churned",
    "dropout",
    "readmitted",
    "default",
    "fraud",
    "positive",
    "yes",
    "true",
    "1",
}

_MODERATE_RISK_LABELS = {
    "moderate",
    "moderate_risk",
    "medium",
    "medium_risk",
    "warning",
    "watch",
}

_LOW_RISK_LABELS = {
    "low",
    "low_risk",
    "minor",
    "minimal",
}

_NO_RISK_LABELS = {
    "no_risk",
    "none",
    "normal",
    "normal_operation",
    "safe",
    "healthy",
    "benign",
    "on_time",
    "retained",
    "clear",
    "negative",
    "no",
    "false",
    "0",
}


def resolve_positive_risk_class(classes: list[str]) -> str:
    """
    Determine which class represents the adverse/positive risk class for binary classification.
    Checks against explicit high-risk labels and benign/safe labels.
    If inconclusive or multi-class, falls back to classes[-1].
    """
    if not classes:
        return ""
    if len(classes) == 2:
        c0, c1 = str(classes[0]), str(classes[1])
        c0_l, c1_l = c0.lower(), c1.lower()
        if c1_l in _HIGH_RISK_LABELS:
            return c1
        if c0_l in _HIGH_RISK_LABELS:
            return c0
        if (
            (c0_l in _NO_RISK_LABELS or c0_l in _LOW_RISK_LABELS)
            and c1_l not in _NO_RISK_LABELS
            and c1_l not in _LOW_RISK_LABELS
        ):
            return c1
        if (
            (c1_l in _NO_RISK_LABELS or c1_l in _LOW_RISK_LABELS)
            and c0_l not in _NO_RISK_LABELS
            and c0_l not in _LOW_RISK_LABELS
        ):
            return c0
    for cls in classes:
        if str(cls).lower() in _HIGH_RISK_LABELS:
            return str(cls)
    return str(classes[-1])

# Built-in dataset specific regression thresholds & units (documented per benchmark dataset)
BUILTIN_REGRESSION_RISK_CONFIGS: dict[str, dict[str, Any]] = {
    "financial_credit_loss": {
        "units": "USD",
        "thresholds": (1200.0, 2800.0, 5000.0),
        "basis": "Portfolio expected loss bands: <$1,200 No Risk, $1,200-$2,800 Low Risk, $2,800-$5,000 Moderate Risk, >$5,000 High Risk",
    },
    "government_service_demand": {
        "units": "requests/month",
        "thresholds": (650.0, 1150.0, 1650.0),
        "basis": "Municipal capacity strain bands: <650 No Risk, 650-1,150 Low Risk, 1,150-1,650 Moderate Risk, >1,650 High Risk",
    },
    "environment_air_quality_index": {
        "units": "AQI points",
        "thresholds": (50.0, 100.0, 150.0),
        "basis": "Standard AQI bands: <=50 No Risk (Good), 51-100 Low Risk, 101-150 Moderate Risk, >150 High Risk",
    },
    "agriculture_crop_yield": {
        "units": "tons/hectare",
        "invert": True,  # Lower crop yield = higher agronomic risk
        "thresholds": (3.8, 5.0, 6.2),
        "basis": "Agronomic yield shortfall bands: >=6.2 t/ha No Risk, 5.0-6.2 Low Risk, 3.8-5.0 Moderate Risk, <3.8 High Risk",
    },
    "energy_grid_consumption": {
        "units": "MW",
        "thresholds": (750.0, 1150.0, 1400.0),
        "basis": "Regional substation peak load bands: <750 MW No Risk, 750-1,150 MW Low Risk, 1,150-1,400 MW Moderate Risk, >1,400 MW High Risk",
    },
}


def classify_prediction_risk(
    *,
    task_type: str,
    predicted_output: Any,
    probabilities: dict[str, float] | None = None,
    classes: list[str] | None = None,
    dataset_id: str | None = None,
    target_column: str = "",
) -> dict[str, Any]:
    """
    Determine the 4-level semantic risk category (NO RISK, LOW RISK, MODERATE RISK, HIGH RISK)
    when a valid class mapping or dataset-specific threshold exists.
    """
    if task_type == "classification":
        pred_str = str(predicted_output).strip()
        pred_lower = pred_str.lower()

        # Check if binary classification has a known positive risk class so we can use
        # 4-band probability stratification (<0.20 NO RISK, 0.20-0.45 LOW RISK, 0.45-0.70 MODERATE RISK, >=0.70 HIGH RISK)
        if probabilities and classes and len(classes) == 2:
            c0, c1 = str(classes[0]), str(classes[1])
            pos_cls: str | None = None
            if c1.lower() in _HIGH_RISK_LABELS:
                pos_cls = c1
            elif c0.lower() in _HIGH_RISK_LABELS:
                pos_cls = c0
            elif c0.lower() in _NO_RISK_LABELS or c0.lower() in _LOW_RISK_LABELS:
                pos_cls = c1
            elif c1.lower() in _NO_RISK_LABELS or c1.lower() in _LOW_RISK_LABELS:
                pos_cls = c0

            if pos_cls is not None and pos_cls in probabilities:
                risk_prob = float(probabilities[pos_cls])
                if risk_prob < 0.20:
                    spec = RISK_LEVEL_SPECS["NO_RISK"]
                elif risk_prob < 0.45:
                    spec = RISK_LEVEL_SPECS["LOW_RISK"]
                elif risk_prob < 0.70:
                    spec = RISK_LEVEL_SPECS["MODERATE_RISK"]
                else:
                    spec = RISK_LEVEL_SPECS["HIGH_RISK"]

                return {
                    **spec,
                    "is_mapped": True,
                    "risk_score": round(risk_prob, 4),
                    "positive_risk_class": pos_cls,
                    "mapping_basis": (
                        f"Binary risk probability P({target_column}={pos_cls}) = {risk_prob * 100:.1f}% "
                        f"mapped to 4-tier thresholds (<20% No Risk, 20-45% Low, 45-70% Moderate, >=70% High)."
                    ),
                }

        # Direct semantic class label mapping (multiclass or uncalibrated)
        if pred_lower in _NO_RISK_LABELS:
            spec = RISK_LEVEL_SPECS["NO_RISK"]
            return {
                **spec,
                "is_mapped": True,
                "mapping_basis": f"Target class '{pred_str}' maps to NO RISK.",
            }
        if pred_lower in _LOW_RISK_LABELS:
            spec = RISK_LEVEL_SPECS["LOW_RISK"]
            return {
                **spec,
                "is_mapped": True,
                "mapping_basis": f"Target class '{pred_str}' maps to LOW RISK.",
            }
        if pred_lower in _MODERATE_RISK_LABELS:
            spec = RISK_LEVEL_SPECS["MODERATE_RISK"]
            return {
                **spec,
                "is_mapped": True,
                "mapping_basis": f"Target class '{pred_str}' maps to MODERATE RISK.",
            }
        if pred_lower in _HIGH_RISK_LABELS:
            spec = RISK_LEVEL_SPECS["HIGH_RISK"]
            return {
                **spec,
                "is_mapped": True,
                "mapping_basis": f"Target class '{pred_str}' maps to HIGH RISK.",
            }

        return {
            "category": f"CLASS: {pred_str}",
            "code": "UNMAPPED",
            "color": "neutral",
            "hex": "#475569",
            "is_mapped": False,
            "mapping_basis": (
                f"Target column '{target_column}' uses custom class labels ({pred_str}); "
                "displaying raw predicted class without arbitrary risk categorization."
            ),
        }

    # Regression task
    val = try_parse_float(predicted_output)
    reg_cfg = BUILTIN_REGRESSION_RISK_CONFIGS.get(dataset_id or "")
    if val is not None and reg_cfg is not None:
        t1, t2, t3 = reg_cfg["thresholds"]
        invert = bool(reg_cfg.get("invert", False))
        if not invert:
            if val < t1:
                spec = RISK_LEVEL_SPECS["NO_RISK"]
            elif val < t2:
                spec = RISK_LEVEL_SPECS["LOW_RISK"]
            elif val < t3:
                spec = RISK_LEVEL_SPECS["MODERATE_RISK"]
            else:
                spec = RISK_LEVEL_SPECS["HIGH_RISK"]
        else:
            if val >= t3:
                spec = RISK_LEVEL_SPECS["NO_RISK"]
            elif val >= t2:
                spec = RISK_LEVEL_SPECS["LOW_RISK"]
            elif val >= t1:
                spec = RISK_LEVEL_SPECS["MODERATE_RISK"]
            else:
                spec = RISK_LEVEL_SPECS["HIGH_RISK"]

        return {
            **spec,
            "is_mapped": True,
            "units": reg_cfg.get("units", ""),
            "mapping_basis": reg_cfg["basis"],
        }

    return {
        "category": "NUMERICAL ESTIMATE",
        "code": "UNMAPPED",
        "color": "neutral",
        "hex": "#475569",
        "is_mapped": False,
        "units": "",
        "mapping_basis": (
            f"Continuous regression target '{target_column}' has no domain risk threshold configured; "
            "displaying raw numerical prediction."
        ),
    }


def build_dataset_exploration(
    *,
    headers: list[str],
    rows: list[dict[str, Any]],
    numerical_features: list[str],
    categorical_features: list[str],
    target_column: str,
) -> dict[str, Any]:
    """
    Compute genuine Exploratory Data Analysis (EDA) summaries from the dataset:
    - Missing-value counts per column
    - Numerical feature 5-number summaries (min, q1, median, q3, max, mean) and 5-bin histograms
    - Categorical feature frequency distributions
    - Pairwise Pearson correlation matrix across numerical features
    - Feature schema metadata (defaults, options, ranges) to drive Step 2's dynamic input form
    """
    total_rows = max(1, len(rows))
    missing_summary: list[dict[str, Any]] = []
    for col in headers:
        miss = sum(1 for r in rows if is_missing(r.get(col)))
        missing_summary.append(
            {
                "column": col,
                "missing_count": miss,
                "missing_pct": round((miss / total_rows) * 100.0, 2),
            }
        )

    numerical_distributions: list[dict[str, Any]] = []
    feature_schema: list[dict[str, Any]] = []
    numeric_vectors: dict[str, list[float | None]] = {}

    for col in numerical_features:
        vals: list[float] = []
        vec: list[float | None] = []
        for r in rows:
            fv = try_parse_float(r.get(col))
            vec.append(fv)
            if fv is not None:
                vals.append(fv)
        numeric_vectors[col] = vec

        if not vals:
            continue
        vals_sorted = sorted(vals)
        n = len(vals_sorted)
        min_v = vals_sorted[0]
        max_v = vals_sorted[-1]
        mean_v = sum(vals_sorted) / n
        q1_v = vals_sorted[int(0.25 * (n - 1))]
        med_v = vals_sorted[int(0.50 * (n - 1))]
        q3_v = vals_sorted[int(0.75 * (n - 1))]

        # 5-bin histogram
        bins_count = 5
        span = (max_v - min_v) if (max_v - min_v) > 1e-9 else 1.0
        bin_width = span / bins_count
        hist_bins: list[dict[str, Any]] = []
        for b in range(bins_count):
            low_edge = min_v + b * bin_width
            high_edge = min_v + (b + 1) * bin_width
            cnt = sum(
                1
                for v in vals_sorted
                if (low_edge <= v < high_edge)
                or (b == bins_count - 1 and low_edge <= v <= high_edge + 1e-9)
            )
            hist_bins.append(
                {
                    "label": f"{low_edge:.1f}–{high_edge:.1f}",
                    "count": cnt,
                }
            )

        numerical_distributions.append(
            {
                "feature": col,
                "count": n,
                "missing_count": len(rows) - n,
                "min": round(min_v, 4),
                "q1": round(q1_v, 4),
                "median": round(med_v, 4),
                "q3": round(q3_v, 4),
                "max": round(max_v, 4),
                "mean": round(mean_v, 4),
                "histogram": hist_bins,
            }
        )
        feature_schema.append(
            {
                "name": col,
                "type": "numerical",
                "default_value": round(med_v, 4),
                "min": round(min_v, 4),
                "max": round(max_v, 4),
                "median": round(med_v, 4),
            }
        )

    categorical_distributions: list[dict[str, Any]] = []
    for col in categorical_features:
        counts: dict[str, int] = {}
        miss = 0
        for r in rows:
            raw = r.get(col)
            if is_missing(raw):
                miss += 1
            else:
                s = str(raw).strip()
                counts[s] = counts.get(s, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        top_cats = [
            {
                "category": k,
                "count": v,
                "pct": round((v / max(1, len(rows) - miss)) * 100.0, 1),
            }
            for k, v in ranked[:8]
        ]
        categorical_distributions.append(
            {
                "feature": col,
                "missing_count": miss,
                "unique_count": len(counts),
                "frequencies": top_cats,
            }
        )
        feature_schema.append(
            {
                "name": col,
                "type": "categorical",
                "default_value": ranked[0][0] if ranked else "",
                "options": [k for k, _ in ranked[:20]],
            }
        )

    # Pairwise Pearson correlation matrix for up to 8 numerical features
    corr_features = [d["feature"] for d in numerical_distributions[:8]]
    corr_matrix: list[list[float]] = []
    for f1 in corr_features:
        row_corrs: list[float] = []
        v1 = numeric_vectors.get(f1, [])
        for f2 in corr_features:
            if f1 == f2:
                row_corrs.append(1.0)
                continue
            v2 = numeric_vectors.get(f2, [])
            pairs = [
                (x, y)
                for x, y in zip(v1, v2)
                if x is not None and y is not None
            ]
            if len(pairs) < 3:
                row_corrs.append(0.0)
                continue
            xs = [p[0] for p in pairs]
            ys = [p[1] for p in pairs]
            mx = sum(xs) / len(xs)
            my = sum(ys) / len(ys)
            num = sum((x - mx) * (y - my) for x, y in pairs)
            den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
            den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
            if den_x > 1e-12 and den_y > 1e-12:
                row_corrs.append(round(num / (den_x * den_y), 3))
            else:
                row_corrs.append(0.0)
        corr_matrix.append(row_corrs)

    # Target distribution
    target_counts: dict[str, int] = {}
    for r in rows:
        tv = r.get(target_column)
        if not is_missing(tv):
            s = str(tv).strip()
            target_counts[s] = target_counts.get(s, 0) + 1

    return {
        "total_rows": len(rows),
        "missing_summary": missing_summary,
        "feature_schema": feature_schema,
        "numerical_distributions": numerical_distributions,
        "categorical_distributions": categorical_distributions,
        "correlation": {
            "features": corr_features,
            "matrix": corr_matrix,
        },
        "target_distribution": [
            {"label": k, "count": v}
            for k, v in sorted(target_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
        ],
    }


def build_column_schema(
    headers: list[str], rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Build per-column schema metadata (type, min/max/median defaults, or category options)
    across all columns of a dataset to drive Step 2 ('ENTER DETAILS') dynamic form fields.
    """
    schema: list[dict[str, Any]] = []
    for col in headers:
        non_missing: list[str] = []
        numeric_vals: list[float] = []
        for r in rows:
            raw = r.get(col)
            if is_missing(raw):
                continue
            s = str(raw).strip()
            non_missing.append(s)
            fv = try_parse_float(s)
            if fv is not None:
                numeric_vals.append(fv)

        missing_count = len(rows) - len(non_missing)
        is_num = (
            len(non_missing) > 0
            and (len(numeric_vals) / len(non_missing)) >= 0.8
        )
        if is_num and numeric_vals:
            vals_sorted = sorted(numeric_vals)
            n = len(vals_sorted)
            min_v = vals_sorted[0]
            max_v = vals_sorted[-1]
            med_v = vals_sorted[int(0.50 * (n - 1))]
            is_integer = all(abs(v - round(v)) < 1e-6 for v in vals_sorted)
            schema.append(
                {
                    "name": col,
                    "type": "numerical",
                    "is_integer": is_integer,
                    "default_value": int(round(med_v)) if is_integer else round(med_v, 2),
                    "min": int(round(min_v)) if is_integer else round(min_v, 2),
                    "max": int(round(max_v)) if is_integer else round(max_v, 2),
                    "median": int(round(med_v)) if is_integer else round(med_v, 2),
                    "missing_count": missing_count,
                }
            )
        else:
            counts: dict[str, int] = {}
            for s in non_missing:
                counts[s] = counts.get(s, 0) + 1
            ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            options = [k for k, _ in ranked[:25]]
            schema.append(
                {
                    "name": col,
                    "type": "categorical",
                    "default_value": options[0] if options else "",
                    "options": options,
                    "unique_count": len(counts),
                    "missing_count": missing_count,
                }
            )
    return schema

