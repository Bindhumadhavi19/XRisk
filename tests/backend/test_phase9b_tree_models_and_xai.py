"""
Phase 9B regression and feature tests:
- Random Forest & Gradient Boosting classifier and regressor wrappers
- Deterministic seeding & conservative bounds
- Linear baseline mathematical preservation & model_type factory validation
- SHAP TreeExplainer dispatch, binary & multiclass normalization, positive-class
  alignment, additivity (< 1e-4), and one-hot source aggregation
- Honest non-directional tree global importance (never fabricating signed weights)
- Primary-only LIME with mixed categorical + numerical tree inputs
- Default prediction API compatibility
"""

from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from app import create_app
from app.database import mongo
from app.errors.exceptions import ValidationAPIError
from app.ml.models import (
    GradientBoostingClassifierWrapper,
    GradientBoostingRegressorWrapper,
    LogisticRegressionClassifier,
    RandomForestClassifierWrapper,
    RandomForestRegressorWrapper,
    RidgeLinearRegressor,
    create_model,
)
from app.ml.pipeline import run_tabular_risk_pipeline


@pytest.fixture(scope="module")
def client():
    backend_tests_dir = str(Path(__file__).resolve().parent)
    if backend_tests_dir not in sys.path:
        sys.path.insert(0, backend_tests_dir)
    from conftest import InMemoryMongoClient, create_authenticated_client

    app = create_app("testing")
    app.config["TESTING"] = True
    mongo.init_app(app, client=InMemoryMongoClient())
    yield create_authenticated_client(app)


def _make_mixed_classification_csv(multiclass: bool = False) -> str:
    rows = ["age,bmi,region,smoker,risk_status"]
    for i in range(42):
        age = 24 + (i * 2) % 52
        bmi = 19.5 + (i % 15) * 1.1
        region = ["North", "South", "East"][i % 3]
        smoker = "yes" if (i % 3 == 0 or age > 55) else "no"
        score = (age - 45) * 0.08 + (bmi - 26) * 0.22 + (1.8 if smoker == "yes" else -1.1)
        if multiclass:
            label = "high_risk" if score > 1.2 else ("low_risk" if score < -0.5 else "moderate_risk")
        else:
            label = "high_risk" if score > 0.3 else "low_risk"
        rows.append(f"{age},{bmi:.1f},{region},{smoker},{label}")
    return "\n".join(rows)


def _make_mixed_regression_csv() -> str:
    rows = ["rainfall,nitrogen,crop_type,yield_score"]
    bonus_map = {"Wheat": 1.2, "Rice": 2.4, "Maize": 0.4}
    for i in range(40):
        rainfall = 420 + i * 11
        nitrogen = 30 + (i % 9) * 6
        crop = ["Wheat", "Rice", "Maize"][i % 3]
        target = 0.005 * rainfall + 0.04 * nitrogen + bonus_map[crop]
        rows.append(f"{rainfall},{nitrogen},{crop},{target:.4f}")
    return "\n".join(rows)


def test_tree_classifier_wrappers_deterministic_and_probability_contracts():
    x_train = [
        [float(i % 7), float((i * 3) % 5), 1.0 if i % 2 == 0 else 0.0]
        for i in range(36)
    ]
    y_train = ["high_risk" if (r[0] + r[2] > 3.5) else "low_risk" for r in x_train]
    x_test = [[6.0, 2.0, 1.0], [1.0, 1.0, 0.0], [4.0, 3.0, 1.0]]

    for cls in (RandomForestClassifierWrapper, GradientBoostingClassifierWrapper):
        m1 = cls(random_state=42).fit(x_train, y_train)
        m2 = cls(random_state=42).fit(x_train, y_train)

        assert m1.model_family == "tree"
        assert m1.classes_ == ["high_risk", "low_risk"]
        assert not hasattr(m1, "get_feature_weights")
        assert len(m1.get_feature_importances()) == 3

        probs1 = m1.predict_proba(x_test)
        probs2 = m2.predict_proba(x_test)
        preds1 = m1.predict(x_test)
        preds2 = m2.predict(x_test)

        assert probs1 == probs2
        assert preds1 == preds2
        assert len(probs1) == len(x_test)
        for pmap, pred in zip(probs1, preds1):
            assert set(pmap.keys()) == {"high_risk", "low_risk"}
            assert all(0.0 <= v <= 1.0 for v in pmap.values())
            assert abs(sum(pmap.values()) - 1.0) <= 0.002
            assert pred == max(pmap.items(), key=lambda kv: kv[1])[0]


def test_tree_regressor_wrappers_deterministic_and_bounds():
    x_train = [[float(i), float((i * 2) % 9), 1.0 if i % 3 == 0 else 0.0] for i in range(36)]
    y_train = [2.5 * r[0] - 0.8 * r[1] + 3.0 * r[2] for r in x_train]
    x_test = [[5.0, 2.0, 1.0], [20.0, 4.0, 0.0]]

    rf = RandomForestRegressorWrapper(n_estimators=999, max_depth=99, random_state=77)
    gb = GradientBoostingRegressorWrapper(n_estimators=999, max_depth=99, random_state=77)
    # Conservative caps enforced cleanly
    assert rf.n_estimators <= 200 and rf.max_depth <= 12 and rf.n_jobs == 1
    assert gb.n_estimators <= 200 and gb.max_depth <= 6

    for cls in (RandomForestRegressorWrapper, GradientBoostingRegressorWrapper):
        r1 = cls(random_state=42).fit(x_train, y_train)
        r2 = cls(random_state=42).fit(x_train, y_train)
        assert r1.model_family == "tree"
        assert not hasattr(r1, "get_feature_weights")
        assert len(r1.get_feature_importances()) == 3
        p1 = r1.predict(x_test)
        p2 = r2.predict(x_test)
        assert p1 == p2
        assert all(isinstance(v, float) for v in p1)


def test_linear_baselines_preserved_and_factory_validates_model_type():
    assert isinstance(create_model(task_type="classification", model_type=None), LogisticRegressionClassifier)
    assert isinstance(create_model(task_type="regression", model_type=None), RidgeLinearRegressor)
    assert isinstance(create_model(task_type="classification", model_type="random_forest"), RandomForestClassifierWrapper)
    assert isinstance(create_model(task_type="classification", model_type="gradient_boosting"), GradientBoostingClassifierWrapper)
    assert isinstance(create_model(task_type="regression", model_type="random_forest"), RandomForestRegressorWrapper)
    assert isinstance(create_model(task_type="regression", model_type="gradient_boosting"), GradientBoostingRegressorWrapper)

    with pytest.raises(ValidationAPIError):
        create_model(task_type="classification", model_type="deep_neural_net")


@pytest.mark.parametrize("model_type,expected_name,expected_space", [
    ("random_forest", "Random_Forest_Classifier", "probability"),
    ("gradient_boosting", "Gradient_Boosting_Classifier", "log_odds"),
])
def test_binary_tree_classification_shap_positive_alignment_onehot_and_lime(
    model_type, expected_name, expected_space
):
    csv_text = _make_mixed_classification_csv(multiclass=False)
    high_risk_input = {"age": 70, "bmi": 33.5, "region": "North", "smoker": "yes"}

    res = run_tabular_risk_pipeline(
        csv_text=csv_text,
        target_column="risk_status",
        task_type="classification",
        model_type=model_type,
        random_seed=42,
        input_record=high_risk_input,
    )

    assert res["model"]["name"] == expected_name
    assert res["model"]["family"] == "tree"
    assert res["model"]["classes"] == ["high_risk", "low_risk"]

    expl = res["explanation"]
    # Honest non-directional tree importance (no fabricated linear weights!)
    assert expl["method"] == "tree_feature_importance"
    assert len(expl["feature_importances"]) == 4  # 4 source features (categoricals aggregated)
    for fi in expl["feature_importances"]:
        assert fi["direction"] == "non_linear"
        assert fi["signed_weight"] is None

    primary = res["primary_prediction"]
    assert primary["top_factors"] == []  # Never fabricate signed w_j * x_j local weights

    shap_meta = expl["shap"]
    shap_primary = primary["shap_explanation"]
    assert shap_meta["status"] == "ok"
    assert shap_meta["explainer"] == "TreeExplainer"
    assert shap_meta["positive_class"] == "high_risk"
    assert shap_meta["target_space"] == expected_space
    assert {item["feature"] for item in shap_meta["global_importances"]} == {"age", "bmi", "region", "smoker"}

    assert shap_primary["status"] == "ok"
    assert shap_primary["explainer"] == "TreeExplainer"
    assert shap_primary["positive_class"] == "high_risk"
    assert shap_primary["target_space"] == expected_space
    assert shap_primary["additivity_error"] < 1e-4

    # High-risk input pushes prediction above baseline toward 'high_risk'
    assert primary["probabilities"]["high_risk"] > 0.5
    assert shap_primary["prediction_value"] > shap_primary["base_value"]

    # LIME runs cleanly on primary prediction only with categorical + numerical inputs
    assert expl["lime"]["status"] == "ok"
    assert expl["lime"]["positive_class"] == "high_risk"
    assert primary["lime_explanation"]["status"] == "ok"
    assert len(primary["lime_explanation"]["top_factors"]) > 0
    for item in res["predictions"]:
        assert "lime_explanation" not in item

    assert set(expl["available_methods"]) == {
        "tree_feature_importance",
        "shap_tree_explainer",
        "lime_tabular",
    }


def test_gradient_boosting_binary_positive_class_at_index_1_alignment():
    """Verify GBDT SHAP sign stays aligned even when positive class is alphabetical classes_[1]."""
    rows = ["x_num,flag"]
    for i in range(40):
        val = float(i - 20)
        lbl = "default" if val > 0 else "benign"  # classes_ == ['benign', 'default'] -> pos_idx = 1
        rows.append(f"{val},{lbl}")
    res = run_tabular_risk_pipeline(
        csv_text="\n".join(rows),
        target_column="flag",
        task_type="classification",
        model_type="gradient_boosting",
        random_seed=42,
        input_record={"x_num": 18.0},
    )
    assert res["model"]["classes"] == ["benign", "default"]
    shap_primary = res["primary_prediction"]["shap_explanation"]
    assert shap_primary["positive_class"] == "default"
    assert shap_primary["target_space"] == "log_odds"
    assert shap_primary["additivity_error"] < 1e-4
    assert res["primary_prediction"]["probabilities"]["default"] > 0.5
    assert shap_primary["prediction_value"] > shap_primary["base_value"]


def test_multiclass_random_forest_and_multiclass_gbdt_shap_handling():
    csv_text = _make_mixed_classification_csv(multiclass=True)
    high_risk_input = {"age": 72, "bmi": 34.0, "region": "North", "smoker": "yes"}

    # Multiclass Random Forest: TreeExplainer normalizes (N, D, C) cleanly with additivity < 1e-4
    rf_res = run_tabular_risk_pipeline(
        csv_text=csv_text,
        target_column="risk_status",
        task_type="classification",
        model_type="random_forest",
        random_seed=42,
        input_record=high_risk_input,
    )
    assert len(rf_res["model"]["classes"]) == 3
    rf_shap = rf_res["primary_prediction"]["shap_explanation"]
    assert rf_shap["status"] == "ok"
    assert rf_shap["explainer"] == "TreeExplainer"
    assert rf_shap["positive_class"] == "high_risk"
    assert rf_shap["target_space"] == "probability"
    assert rf_shap["additivity_error"] < 1e-4
    assert len(rf_res["explanation"]["shap"]["global_importances"]) == 4

    # Multiclass GradientBoostingClassifier: unsupported by shap.TreeExplainer; degrades honestly
    gb_res = run_tabular_risk_pipeline(
        csv_text=csv_text,
        target_column="risk_status",
        task_type="classification",
        model_type="gradient_boosting",
        random_seed=42,
        input_record=high_risk_input,
    )
    assert gb_res["model"]["name"] == "Gradient_Boosting_Classifier"
    assert gb_res["explanation"]["method"] == "tree_feature_importance"
    assert gb_res["explanation"]["shap"]["status"] == "unavailable"
    assert gb_res["explanation"]["lime"]["status"] == "ok"
    assert "shap_tree_explainer" not in gb_res["explanation"]["available_methods"]


@pytest.mark.parametrize("model_type,expected_name", [
    ("random_forest", "Random_Forest_Regressor"),
    ("gradient_boosting", "Gradient_Boosting_Regressor"),
])
def test_tree_regression_shap_additivity_onehot_and_lime(model_type, expected_name):
    csv_text = _make_mixed_regression_csv()
    res = run_tabular_risk_pipeline(
        csv_text=csv_text,
        target_column="yield_score",
        task_type="regression",
        model_type=model_type,
        random_seed=42,
        input_record={"rainfall": 780, "nitrogen": 72, "crop_type": "Rice"},
    )
    assert res["task_type"] == "regression"
    assert res["model"]["name"] == expected_name
    assert res["model"]["family"] == "tree"
    assert res["explanation"]["method"] == "tree_feature_importance"
    assert res["primary_prediction"]["top_factors"] == []

    shap_meta = res["explanation"]["shap"]
    shap_primary = res["primary_prediction"]["shap_explanation"]
    assert shap_meta["status"] == "ok"
    assert shap_meta["explainer"] == "TreeExplainer"
    assert shap_meta["target_space"] == "target_units"
    assert shap_meta["positive_class"] is None
    assert {item["feature"] for item in shap_meta["global_importances"]} == {
        "rainfall",
        "nitrogen",
        "crop_type",
    }

    assert shap_primary["status"] == "ok"
    assert shap_primary["target_space"] == "target_units"
    assert shap_primary["additivity_error"] < 1e-4

    assert res["explanation"]["lime"]["status"] == "ok"
    assert res["primary_prediction"]["lime_explanation"]["status"] == "ok"


def test_prediction_api_preserves_default_baseline_and_accepts_explicit_tree_model(client):
    # Default API behavior unchanged (L2 Logistic Regression + LinearExplainer)
    r_default = client.post(
        "/api/v1/predictions/run",
        json={"dataset_id": "healthcare_clinical_risk", "target_column": "readmission_risk"},
    )
    assert r_default.status_code == 200
    d_default = r_default.get_json()["data"]
    assert d_default["model"]["name"] == "L2_Logistic_Regression"
    assert d_default["explanation"]["method"] == "standardized_model_coefficients"
    assert d_default["explanation"]["shap"]["explainer"] == "LinearExplainer"

    # Explicit tree model preserves full response envelope & MongoDB history persistence
    r_rf = client.post(
        "/api/v1/predictions/run",
        json={
            "dataset_id": "healthcare_clinical_risk",
            "target_column": "readmission_risk",
            "model_type": "random_forest",
        },
    )
    assert r_rf.status_code == 200
    d_rf = r_rf.get_json()["data"]
    assert d_rf["model"]["name"] == "Random_Forest_Classifier"
    assert d_rf["explanation"]["shap"]["explainer"] == "TreeExplainer"
    assert d_rf["explanation"]["lime"]["status"] == "ok"
    assert d_rf["persisted"] is True

    # Verify LIME runs once strictly for primary prediction via pipeline spy
    from app.ml import pipeline as ml_pipeline

    with patch.object(
        ml_pipeline,
        "compute_lime_primary_explanation",
        wraps=ml_pipeline.compute_lime_primary_explanation,
    ) as spy_lime:
        res_spy = ml_pipeline.run_tabular_risk_pipeline(
            csv_text=_make_mixed_classification_csv(multiclass=False),
            target_column="risk_status",
            task_type="classification",
            model_type="gradient_boosting",
            input_record={"age": 65, "bmi": 31.0, "region": "South", "smoker": "yes"},
        )
        assert spy_lime.call_count == 1
        assert res_spy["primary_prediction"]["lime_explanation"]["status"] == "ok"

    # Regression default baseline preserved cleanly too
    r_reg_default = client.post(
        "/api/v1/predictions/run",
        json={"dataset_id": "agriculture_crop_yield", "target_column": "yield_tons_per_hectare"},
    )
    assert r_reg_default.status_code == 200
    assert r_reg_default.get_json()["data"]["model"]["name"] == "Ridge_Linear_Regression"

    r_bad = client.post(
        "/api/v1/predictions/run",
        json={
            "dataset_id": "healthcare_clinical_risk",
            "target_column": "readmission_risk",
            "model_type": "unknown_algo",
        },
    )
    assert r_bad.status_code == 422
