"""
Phase 9C tests for Fair ML Benchmarking Engine & Empirical Validation:
- Identical frozen holdout & CV split fairness across candidates
- Per-fold independent TabularPreprocessor fit (leakage prevention)
- Deterministic reproducibility under random_seed
- Strict classification vs regression metric separation
- Small dataset handling & explicit reliability flags
- Candidate failure isolation & execution-time guardrail
- Latency measurement & zero SHAP/LIME execution during benchmarking
- Larger synthetic linear vs non-linear benchmarking & standalone /benchmark API
"""

from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from app import create_app
from app.database import mongo
from app.ml import advanced_explainability as adv_xai
from app.ml import benchmarking as bench_mod
from app.ml.preprocessing import TabularPreprocessor
from app.ml.synthetic_benchmarks import list_controlled_synthetic_benchmarks


@pytest.fixture(scope="module")
def app_and_client():
    backend_tests_dir = str(Path(__file__).resolve().parent)
    if backend_tests_dir not in sys.path:
        sys.path.insert(0, backend_tests_dir)
    from conftest import InMemoryMongoClient, create_authenticated_client

    app = create_app("testing")
    app.config["TESTING"] = True
    mongo.init_app(app, client=InMemoryMongoClient())
    client = create_authenticated_client(app)
    yield app, client


def _make_cls_csv(n_rows: int = 50) -> str:
    rows = ["age,bmi,region,risk_flag"]
    for i in range(n_rows):
        age = 22 + (i * 3) % 55
        bmi = 19.0 + (i % 14) * 1.2
        region = ["North", "South", "East"][i % 3]
        lbl = "high_risk" if (age * 0.06 + bmi * 0.15 > 6.8) else "low_risk"
        rows.append(f"{age},{bmi:.1f},{region},{lbl}")
    return "\n".join(rows)


def _make_reg_csv(n_rows: int = 50) -> str:
    rows = ["rainfall,nitrogen,crop,yield_val"]
    bonus = {"Wheat": 1.2, "Rice": 2.1, "Maize": 0.3}
    for i in range(n_rows):
        rain = 400 + i * 8
        nit = 25 + (i % 10) * 5
        crop = ["Wheat", "Rice", "Maize"][i % 3]
        val = 0.005 * rain + 0.04 * nit + bonus[crop]
        rows.append(f"{rain},{nit},{crop},{val:.4f}")
    return "\n".join(rows)


def test_identical_split_fairness_and_fold_specific_preprocessor_fit():
    csv_text = _make_cls_csv(50)
    recorded_splits: dict[str, list[tuple[int, int, tuple[float, ...], tuple[float, ...]]]] = {}
    orig_eval = bench_mod._evaluate_candidate_split

    def spy_eval(*, model, task_type, x_train, y_train, x_test, y_test, positive_class):
        key = model.model_name
        recorded_splits.setdefault(key, []).append(
            (len(x_train), len(x_test), tuple(round(v, 5) for v in x_train[0]), tuple(round(v, 5) for v in x_test[0]))
        )
        return orig_eval(
            model=model,
            task_type=task_type,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            positive_class=positive_class,
        )

    fit_row_counts: list[int] = []
    orig_fit = TabularPreprocessor.fit

    def spy_prep_fit(self, x_train, feature_columns):
        fit_row_counts.append(len(x_train))
        return orig_fit(self, x_train, feature_columns)

    with (
        patch.object(bench_mod, "_evaluate_candidate_split", side_effect=spy_eval),
        patch.object(TabularPreprocessor, "fit", spy_prep_fit),
        patch.object(adv_xai, "compute_shap_explanations") as spy_shap,
        patch.object(adv_xai, "compute_lime_primary_explanation") as spy_lime,
    ):
        res = bench_mod.run_model_benchmark(
            csv_text=csv_text,
            target_column="risk_flag",
            task_type="classification",
            cv_folds=5,
            random_seed=42,
        )

    # Zero SHAP/LIME executed during benchmarking
    assert spy_shap.call_count == 0
    assert spy_lime.call_count == 0
    assert res["validation_config"]["xai_computed_per_candidate"] is False

    # Identical split sizes & encoded row hashes across all 3 candidates (1 holdout + 5 CV folds = 6 splits each)
    assert len(recorded_splits) == 3
    signatures = list(recorded_splits.values())
    assert signatures[0] == signatures[1] == signatures[2]
    assert len(signatures[0]) == 6

    # Preprocessor fitted ONLY on holdout train (40 rows) + once per fold (~40 rows), NEVER full 50 rows
    assert len(fit_row_counts) == 6  # 1 holdout + 5 folds (reused cleanly across candidates)
    assert all(cnt < 50 for cnt in fit_row_counts)


def test_leakage_prevention_with_extreme_outlier_in_test_partition():
    """Confirm extreme test-only values do not contaminate CV training fold scaling statistics."""
    rows = ["signal,target"]
    for i in range(40):
        val = 10.0 + (i % 5)
        lbl = "high_risk" if (i % 5) >= 3 else "low_risk"
        rows.append(f"{val},{lbl}")
    # Inject extreme value on row 0; under CV only folds excluding row 0 fit without seeing 1e6
    rows[1] = "1000000.0,high_risk"
    csv_text = "\n".join(rows)

    fit_max_vals: list[float] = []
    orig_fit = TabularPreprocessor.fit

    def spy_fit(self, x_train, feature_columns):
        fit_max_vals.append(max(float(r["signal"]) for r in x_train))
        return orig_fit(self, x_train, feature_columns)

    with patch.object(TabularPreprocessor, "fit", spy_fit):
        bench_mod.run_model_benchmark(
            csv_text=csv_text,
            target_column="target",
            task_type="classification",
            cv_folds=5,
            random_seed=42,
        )

    # Whenever the outlier lands in the test split/fold, that fold's fit sees max <= 14.0 (zero leakage)
    assert any(m <= 15.0 for m in fit_max_vals)


def test_deterministic_and_strict_metric_separation_cls_vs_reg():
    cls_csv = _make_cls_csv(50)
    reg_csv = _make_reg_csv(50)

    r1 = bench_mod.run_model_benchmark(csv_text=cls_csv, target_column="risk_flag", random_seed=42)
    r2 = bench_mod.run_model_benchmark(csv_text=cls_csv, target_column="risk_flag", random_seed=42)
    assert r1["validation_config"]["split_fingerprint"] == r2["validation_config"]["split_fingerprint"]
    assert [c["cv_metrics"] for c in r1["candidates"]] == [c["cv_metrics"] for c in r2["candidates"]]

    assert r1["task_type"] == "classification"
    for cand in r1["candidates"]:
        assert cand["status"] == "ok"
        assert cand["holdout_train_time_ms"] >= 0.0
        assert cand["holdout_inference_time_ms"] >= 0.0
        assert cand["cv_train_time_ms"]["mean"] >= 0.0
        ho_keys = set(cand["holdout_metrics"].keys())
        assert {"accuracy", "precision_macro", "recall_macro", "f1_macro"} <= ho_keys
        assert {"mae", "rmse", "r2"}.isdisjoint(ho_keys)

    reg_res = bench_mod.run_model_benchmark(csv_text=reg_csv, target_column="yield_val", random_seed=42)
    assert reg_res["task_type"] == "regression"
    for cand in reg_res["candidates"]:
        assert cand["status"] == "ok"
        ho_keys = set(cand["holdout_metrics"].keys())
        assert {"mae", "mse", "rmse", "r2", "explained_variance"} <= ho_keys
        assert {"accuracy", "f1_macro", "roc_auc", "brier_score"}.isdisjoint(ho_keys)


def test_small_dataset_handling_failure_isolation_and_timeout_guardrail():
    # Small dataset (20 rows) triggers explicit small_sample_cv_warning & adapts folds safely
    small_reg = _make_reg_csv(20)
    small_res = bench_mod.run_model_benchmark(
        csv_text=small_reg, target_column="yield_val", task_type="regression", cv_folds=5
    )
    assert small_res["validation_config"]["small_sample_cv_warning"] is True
    assert "Small-sample" in small_res["validation_config"]["cv_reliability_note"]
    assert all(c["status"] == "ok" for c in small_res["candidates"])

    # Candidate failure isolation: invalid model fails cleanly while valid candidates succeed
    cls_csv = _make_cls_csv(50)
    iso_res = bench_mod.run_model_benchmark(
        csv_text=cls_csv,
        target_column="risk_flag",
        candidate_models=["logistic_regression", "nonexistent_algo", "random_forest"],
    )
    statuses = {c["model_type"]: c["status"] for c in iso_res["candidates"]}
    assert statuses["logistic_regression"] == "ok"
    assert statuses["nonexistent_algo"] == "failed"
    assert statuses["random_forest"] == "ok"

    # Execution time guardrail skips cleanly
    to_res = bench_mod.run_model_benchmark(
        csv_text=cls_csv,
        target_column="risk_flag",
        max_execution_seconds=-1.0,
    )
    assert all(c["status"] == "skipped_timeout_guardrail" for c in to_res["candidates"])


def test_synthetic_linear_and_nonlinear_patterns_and_benchmark_api(app_and_client):
    app, client = app_and_client

    # Verify synthetic datasets run cleanly and remain clearly tagged as controlled synthetic data
    for spec in list_controlled_synthetic_benchmarks():
        res = bench_mod.run_model_benchmark(
            csv_text=spec["csv_text"],
            target_column=spec["target_column"],
            task_type=spec["task_type"],
            cv_folds=5,
            random_seed=42,
        )
        assert res["dataset_summary"]["total_valid_rows"] == 400
        assert res["validation_config"]["effective_cv_folds"] == 5
        assert res["validation_config"]["small_sample_cv_warning"] is False
        assert len(res["candidates"]) == 3
        assert all(c["status"] == "ok" for c in res["candidates"])

    # API endpoint protection + compact persistence + preserved /predictions/run default
    with app.test_client() as raw_client:
        assert raw_client.post(
            "/api/v1/predictions/benchmark",
            json={"dataset_id": "healthcare_clinical_risk", "target_column": "readmission_risk"},
        ).status_code == 401

    resp = client.post(
        "/api/v1/predictions/benchmark",
        json={"dataset_id": "healthcare_clinical_risk", "target_column": "readmission_risk", "cv_folds": 3},
    )
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert data["benchmark_id"].startswith("bench_")
    assert data["persisted"] is True
    assert len(data["candidates"]) == 3
    # Ensure NO per-fold prediction arrays exist inside persisted document
    with app.app_context():
        bench_doc = mongo.get_collection("benchmark_runs").find_one(
            {"benchmark_id": data["benchmark_id"]}
        )
    assert bench_doc is not None
    assert all(
        "predictions" not in c and "fold_predictions" not in c
        for c in bench_doc["candidates"]
    )

    # Existing default prediction endpoint stays unchanged
    pred_resp = client.post(
        "/api/v1/predictions/run",
        json={"dataset_id": "healthcare_clinical_risk", "target_column": "readmission_risk"},
    )
    assert pred_resp.status_code == 200
    assert pred_resp.get_json()["data"]["model"]["name"] == "L2_Logistic_Regression"
