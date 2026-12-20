"""
Phase 9E — Stage 2 Tests: Evaluation Reliability, Uncertainty & XAI Stability.

Covers:
1. Binary and multiclass Expected Calibration Error (ECE), MCE, and scalar PR-AUC.
2. Honest unavailable calibration handling (never substituting 0.0) & imbalance/small-sample warnings.
3. Leakage-free split-conformal regression prediction intervals & insufficient calibration handling.
4. Optional multi-seed LIME stability (Jaccard & Spearman) and SHAP background sensitivity.
5. XAI execution time & sample cap guardrails preserving predictions and baseline XAI.
6. Endpoint auth protection (`POST /api/v1/predictions/xai-stability`) & zero raw sensitive persistence.
"""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

_BACKEND_TESTS_DIR = str(Path(__file__).resolve().parent)
if _BACKEND_TESTS_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_TESTS_DIR)

from app import create_app
from app.database import mongo
from app.ml import advanced_explainability as adv_xai
from app.ml.evaluation import (
    assess_sample_and_imbalance_warnings,
    build_classification_diagnostics,
    compute_calibration_summary,
    compute_split_conformal_regression_uncertainty,
    evaluate_classification,
)
from app.ml.pipeline import run_tabular_risk_pipeline
from app.ml.preprocessing import TabularPreprocessor
from conftest import InMemoryMongoClient, create_authenticated_client


@pytest.fixture
def isolated_app():
    app = create_app("testing")
    app.config["TESTING"] = True
    mongo.init_app(app, client=InMemoryMongoClient())
    return app


def _make_reg_csv(n_rows: int = 80) -> str:
    rows = ["x1,x2,region,y"]
    for i in range(n_rows):
        x1 = 10.0 + i * 1.5
        x2 = (i % 7) * 2.0
        reg = "North" if i % 2 == 0 else "South"
        noise = ((i % 5) - 2) * 1.2
        y = 2.0 * x1 - 1.5 * x2 + (3.0 if reg == "North" else -2.0) + noise
        rows.append(f"{x1:.2f},{x2:.2f},{reg},{y:.4f}")
    return "\n".join(rows)


def _make_cls_csv(n_rows: int = 60, *, imbalanced: bool = False, multiclass: bool = False) -> str:
    rows = ["age,score,segment,target"]
    for i in range(n_rows):
        age = 20 + (i * 3) % 55
        score = round((i % 15) / 14.0, 3)
        seg = ["A", "B", "C"][i % 3]
        if multiclass:
            lbl = "high_risk" if score > 0.68 else ("moderate_risk" if score > 0.34 else "low_risk")
        elif imbalanced:
            lbl = "high_risk" if (i % 10 == 0) else "low_risk"
        else:
            lbl = "high_risk" if (score > 0.5 or age > 55) else "low_risk"
        rows.append(f"{age},{score},{seg},{lbl}")
    return "\n".join(rows)


def test_binary_ece_mce_pr_auc_and_unavailable_cases():
    # Known binary predictions across two populated bins:
    # Bin [0.8, 1.0]: 2 items with p=0.9 (1 pos, 1 neg -> obs=0.5, gap=0.4)
    # Bin [0.0, 0.2]: 2 items with p=0.1 (0 pos, 2 neg -> obs=0.0, gap=0.1)
    # Exact ECE = (2/4)*0.4 + (2/4)*0.1 = 0.25; Exact MCE = 0.4
    y_true = ["high_risk", "low_risk", "low_risk", "low_risk"]
    y_pred = ["high_risk", "high_risk", "low_risk", "low_risk"]
    y_proba = [
        {"high_risk": 0.9, "low_risk": 0.1},
        {"high_risk": 0.9, "low_risk": 0.1},
        {"high_risk": 0.1, "low_risk": 0.9},
        {"high_risk": 0.1, "low_risk": 0.9},
    ]

    metrics = evaluate_classification(y_true, y_pred, y_proba, positive_class="high_risk")
    assert metrics["ece"] == pytest.approx(0.25, abs=1e-4)
    assert metrics["mce"] == pytest.approx(0.4, abs=1e-4)
    assert 0.0 <= metrics["pr_auc"] <= 1.0

    # When probabilities are missing, calibration must report unavailable (never 0.0)
    no_prob_summary = compute_calibration_summary(y_true, None, classes=["high_risk", "low_risk"])
    assert no_prob_summary["status"] == "unavailable"
    assert no_prob_summary["ece"] is None
    assert no_prob_summary["mce"] is None

    # When only 1 class exists in y_true, PR-AUC is undefined and omitted (not 0.0)
    single_cls = evaluate_classification(
        ["low_risk", "low_risk"],
        ["low_risk", "low_risk"],
        [{"high_risk": 0.1, "low_risk": 0.9}, {"high_risk": 0.2, "low_risk": 0.8}],
        positive_class="high_risk",
    )
    assert "pr_auc" not in single_cls
    assert "roc_auc" not in single_cls


def test_multiclass_calibration_and_imbalance_warnings():
    y_true = ["high_risk", "moderate_risk", "low_risk", "low_risk", "high_risk", "moderate_risk"]
    y_pred = ["high_risk", "moderate_risk", "low_risk", "high_risk", "high_risk", "low_risk"]
    y_proba = [
        {"high_risk": 0.85, "moderate_risk": 0.10, "low_risk": 0.05},
        {"high_risk": 0.15, "moderate_risk": 0.70, "low_risk": 0.15},
        {"high_risk": 0.10, "moderate_risk": 0.10, "low_risk": 0.80},
        {"high_risk": 0.65, "moderate_risk": 0.20, "low_risk": 0.15},
        {"high_risk": 0.75, "moderate_risk": 0.15, "low_risk": 0.10},
        {"high_risk": 0.20, "moderate_risk": 0.30, "low_risk": 0.50},
    ]
    diag = build_classification_diagnostics(
        y_true, y_pred, classes=["high_risk", "low_risk", "moderate_risk"], y_proba=y_proba
    )
    assert diag["calibration_summary"]["status"] == "ok"
    assert diag["calibration_summary"]["calibration_mode"] == "multiclass_top_class_confidence"
    assert 0.0 <= diag["calibration_summary"]["ece"] <= 1.0
    assert 0.0 <= diag["calibration_summary"]["mce"] <= 1.0

    # Imbalance and missing-holdout-class warnings
    warnings_list = assess_sample_and_imbalance_warnings(
        task_type="classification",
        total_valid_rows=60,
        train_rows=50,
        test_rows=10,
        y_train=["low_risk"] * 45 + ["high_risk"] * 4 + ["rare_cls"],
        y_test=["low_risk"] * 9 + ["high_risk"] * 1,
    )
    codes = {w["code"] for w in warnings_list}
    assert {"SMALL_SAMPLE_WARNING", "MISSING_HOLDOUT_CLASSES", "CLASS_IMBALANCE_WARNING"} <= codes


def test_split_conformal_leakage_prevention_and_insufficient_samples():
    # Larger dataset (N=80 -> train=64) supports dedicated split-conformal calibration
    reg_csv = _make_reg_csv(80)
    res = run_tabular_risk_pipeline(
        csv_text=reg_csv,
        target_column="y",
        task_type="regression",
        model_type="ridge_regression",
        random_seed=42,
    )
    conf = res["evaluation_details"]["conformal_uncertainty"]
    assert conf["status"] == "ok"
    assert conf["residuals_source"] == "dedicated_calibration_partition_only"
    assert conf["calibration_rows"] >= 9
    assert conf["proper_train_rows"] + conf["calibration_rows"] == res["dataset_summary"]["train_rows"]
    assert "NOT guaranteed individual certainty" in conf["note"]
    assert conf["empirical_holdout_coverage"] >= 0.7

    prim_interval = res["primary_prediction"]["prediction_interval"]
    assert prim_interval["status"] == "ok"
    pred_v = res["primary_prediction"]["predicted_value"]
    assert prim_interval["lower_bound"] <= pred_v <= prim_interval["upper_bound"]

    # Leakage verification: conformal fit uses only proper_train rows (< n_train) and never touches cal or test
    fit_sizes: list[int] = []
    orig_fit = TabularPreprocessor.fit

    def spy_fit(self, x_tr, cols):
        fit_sizes.append(len(x_tr))
        return orig_fit(self, x_tr, cols)

    x_train_raw = [{"x1": float(i), "x2": float(i % 5), "region": "North"} for i in range(40)]
    y_train = [2.0 * r["x1"] + 0.5 * r["x2"] for r in x_train_raw]
    with patch.object(TabularPreprocessor, "fit", spy_fit):
        direct_conf = compute_split_conformal_regression_uncertainty(
            x_train_raw=x_train_raw,
            y_train=y_train,
            feature_columns=["x1", "x2", "region"],
            random_seed=42,
        )
    assert direct_conf["status"] == "ok"
    assert fit_sizes == [direct_conf["proper_train_rows"]]
    assert direct_conf["proper_train_rows"] < len(x_train_raw)

    # Small sample regression (N=16 -> train=13 < 20): explicit unavailable state
    small_res = run_tabular_risk_pipeline(
        csv_text=_make_reg_csv(16),
        target_column="y",
        task_type="regression",
        random_seed=42,
    )
    assert small_res["evaluation_details"]["conformal_uncertainty"]["status"] == "unavailable"
    assert "Insufficient training rows" in small_res["evaluation_details"]["conformal_uncertainty"]["reason"]
    assert small_res["primary_prediction"]["prediction_interval"]["status"] == "unavailable"
    assert small_res["evaluation_details"]["small_sample_warning"] is True


def test_optional_xai_stability_diagnostic_and_endpoint_isolation(isolated_app):
    client = create_authenticated_client(
        isolated_app, email="stage2_xai@xrisk.io", name="Stage 2 QA"
    )
    cls_csv = _make_cls_csv(60)
    secret_rec = {"age": 52, "score": 0.81, "segment": "PRIVATE_TOKEN_STAGE2"}

    # Normal /predictions/run must NOT invoke evaluate_explanation_stability
    with patch.object(adv_xai, "evaluate_explanation_stability") as spy_stab:
        pred_resp = client.post(
            "/api/v1/predictions/run",
            json={
                "csv_text": cls_csv,
                "target_column": "target",
                "task_type": "classification",
                "model_type": "random_forest",
                "input_record": secret_rec,
            },
        )
    assert pred_resp.status_code == 200
    assert spy_stab.call_count == 0

    # Unauthenticated access to /predictions/xai-stability must return 401
    with isolated_app.test_client() as raw_client:
        assert raw_client.post(
            "/api/v1/predictions/xai-stability",
            json={"dataset_id": "healthcare_clinical_risk", "target_column": "readmission_risk"},
        ).status_code == 401

    # On-demand stability endpoint across linear and tree estimators (reproducible & zero raw persistence)
    payload = {
        "csv_text": cls_csv,
        "target_column": "target",
        "task_type": "classification",
        "model_type": "random_forest",
        "random_seed": 42,
        "n_seeds": 3,
        "top_k": 3,
        "input_record": secret_rec,
    }
    r1 = client.post("/api/v1/predictions/xai-stability", json=payload)
    r2 = client.post("/api/v1/predictions/xai-stability", json=payload)
    assert r1.status_code == 200 and r2.status_code == 200
    d1, d2 = r1.get_json()["data"], r2.get_json()["data"]

    assert d1["lime_stability"] == d2["lime_stability"]
    assert d1["shap_stability"] == d2["shap_stability"]
    assert d1["lime_stability"]["status"] == "ok"
    assert d1["lime_stability"]["seeds_tested"] == [42, 43, 44]
    assert 0.0 <= d1["lime_stability"]["mean_top_k_jaccard"] <= 1.0
    assert d1["shap_stability"]["status"] == "ok"
    assert d1["shap_stability"]["explainer"] == "TreeExplainer"
    assert "PRIVATE_TOKEN_STAGE2" not in json.dumps(d1)

    # Stability call must NOT create prediction_history documents
    with isolated_app.app_context():
        hist_count = mongo.get_collection("prediction_history").count_documents(
            {"user_id": client.user["user_id"]}
        )
    assert hist_count == 1  # Only the initial /predictions/run above


def test_single_feature_and_unsupported_stability_edge_cases():
    # Single numeric feature: Spearman correlation cannot be computed -> None (not 0.0)
    rows = ["x1,y"] + [f"{i * 1.5},{'high' if i > 9 else 'low'}" for i in range(20)]
    csv_1d = "\n".join(rows)
    res_1d = run_tabular_risk_pipeline(csv_text=csv_1d, target_column="y", task_type="classification")
    assert res_1d["metrics"]["accuracy"] >= 0.0

    from app.ml.pipeline import run_explainability_stability_diagnostic
    stab_1d = run_explainability_stability_diagnostic(
        csv_text=csv_1d, target_column="y", task_type="classification", n_seeds=2
    )
    assert stab_1d["lime_stability"]["status"] == "ok"
    assert stab_1d["lime_stability"]["mean_spearman_rank_correlation"] is None
    assert stab_1d["lime_stability"]["rank_correlation_note"] is not None

    # Unsupported multiclass GBDT SHAP stability degrades honestly to unavailable
    multi_csv = _make_cls_csv(45, multiclass=True)
    stab_gb_multi = run_explainability_stability_diagnostic(
        csv_text=multi_csv,
        target_column="target",
        task_type="classification",
        model_type="gradient_boosting",
        n_seeds=2,
    )
    assert stab_gb_multi["shap_stability"]["status"] == "unavailable"
    assert "GradientBoostingClassifier multiclass" in stab_gb_multi["shap_stability"]["reason"]


def test_xai_timeout_and_background_cap_guardrails_preserve_predictions(isolated_app):
    cls_csv = _make_cls_csv(60)
    with isolated_app.app_context():
        isolated_app.config["XAI_MAX_EXECUTION_SECONDS"] = 0.0
        res_timeout = run_tabular_risk_pipeline(
            csv_text=cls_csv,
            target_column="target",
            task_type="classification",
            model_type="logistic_regression",
            random_seed=42,
        )

    # Prediction & metrics succeed cleanly despite XAI timeout
    assert res_timeout["metrics"]["accuracy"] >= 0.0
    assert res_timeout["primary_prediction"]["predicted_class"] in {"high_risk", "low_risk"}
    assert len(res_timeout["explanation"]["feature_importances"]) > 0
    assert res_timeout["explanation"]["shap"]["status"] == "unavailable"
    assert res_timeout["explanation"]["shap"]["timed_out"] is True
    assert res_timeout["explanation"]["lime"]["status"] == "unavailable"
    assert res_timeout["explanation"]["lime"]["timed_out"] is True
    assert res_timeout["provenance"]["model"]["model_type"] == "logistic_regression"

    # Background sample capping applies deterministically
    with isolated_app.app_context():
        isolated_app.config["XAI_MAX_EXECUTION_SECONDS"] = 15.0
        isolated_app.config["XAI_SHAP_MAX_BACKGROUND_ROWS"] = 12
        isolated_app.config["XAI_LIME_MAX_BACKGROUND_ROWS"] = 15
        res_capped = run_tabular_risk_pipeline(
            csv_text=cls_csv,
            target_column="target",
            task_type="classification",
            model_type="random_forest",
            random_seed=42,
        )
    assert res_capped["explanation"]["shap"]["background_sample_count"] == 12
    assert res_capped["explanation"]["shap"]["background_capped"] is True
    assert res_capped["explanation"]["lime"]["background_sample_count"] == 15
    assert res_capped["explanation"]["lime"]["background_capped"] is True
