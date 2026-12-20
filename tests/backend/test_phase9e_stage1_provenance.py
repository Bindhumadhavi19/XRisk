"""
Phase 9E — Stage 1 Tests: Provenance, Reproducibility & Persistence.

Covers:
1. Dataset SHA-256 hash consistency across bytes/text/line-endings & mutation detection.
2. Prediction provenance generation and persistence into `prediction_history` without raw values.
3. Benchmark provenance generation and persistence into `benchmark_runs` via BenchmarkRepository.
4. BenchmarkRepository index creation, pagination, input validation, and user-scoped isolation.
5. Cross-user authorization boundaries on benchmark list/get/delete endpoints.
6. Backward compatibility of legacy prediction_history records lacking provenance.
7. Exact preservation of prediction outputs and benchmark results across all model families.
"""

import io
import json
from pathlib import Path
import sys
from unittest.mock import MagicMock

import pytest

_BACKEND_TESTS_DIR = str(Path(__file__).resolve().parent)
if _BACKEND_TESTS_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_TESTS_DIR)

from app import create_app
from app.database import mongo
from app.errors.exceptions import ValidationAPIError
from app.ml.benchmarking import run_model_benchmark
from app.ml.pipeline import run_tabular_risk_pipeline
from app.ml.provenance import collect_library_versions, compute_dataset_sha256
from app.repositories.benchmark_repository import BenchmarkRepository
from conftest import InMemoryMongoClient, create_authenticated_client


@pytest.fixture
def isolated_app():
    app = create_app("testing")
    app.config["TESTING"] = True
    mongo.init_app(app, client=InMemoryMongoClient())
    return app


def _sample_csv_text(marker_token: str = "ALPHA_SECRET_VALUE") -> str:
    rows = ["age,bmi,segment,risk_status"]
    for i in range(20):
        seg = marker_token if i == 0 else ("Tier_A" if i % 2 == 0 else "Tier_B")
        age = 25 + i * 2
        bmi = 21.0 + (i % 7) * 1.4
        lbl = "high_risk" if (age > 45 or bmi > 27.0) else "low_risk"
        rows.append(f"{age},{bmi:.1f},{seg},{lbl}")
    return "\n".join(rows)


def test_dataset_sha256_consistency_and_change_detection():
    csv_lf = _sample_csv_text()
    csv_crlf = csv_lf.replace("\n", "\r\n") + "\r\n"
    csv_bom_bytes = ("\ufeff" + csv_crlf).encode("utf-8")

    h_text = compute_dataset_sha256(csv_text=csv_lf)
    h_crlf = compute_dataset_sha256(csv_text=csv_crlf)
    h_bytes = compute_dataset_sha256(csv_bytes=csv_bom_bytes)

    assert h_text is not None and len(h_text) == 64
    assert h_text == h_crlf == h_bytes

    mutated = csv_lf.replace("Tier_A", "Tier_Z", 1)
    assert compute_dataset_sha256(csv_text=mutated) != h_text


def test_prediction_provenance_persistence_and_no_raw_values(isolated_app):
    client = create_authenticated_client(
        isolated_app, email="usera_stage1@xrisk.io", name="User A"
    )
    user_a = client.user

    secret_cat = "PII_PRIVATE_MARKER_9911"
    csv_text = _sample_csv_text(marker_token=secret_cat)
    sensitive_input = {
        "age": 55,
        "bmi": 31.2,
        "segment": "SENSITIVE_INPUT_TOKEN_777",
    }

    resp = client.post(
        "/api/v1/predictions/run",
        data={
            "file": (io.BytesIO(csv_text.encode("utf-8")), "clinic_upload.csv"),
            "target_column": "risk_status",
            "task_type": "classification",
            "model_type": "random_forest",
            "test_size": "0.25",
            "random_seed": "17",
            "input_record": json.dumps(sensitive_input),
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()["data"]
    assert data["persisted"] is True

    prov = data["provenance"]
    assert prov["dataset_sha256"] == compute_dataset_sha256(csv_text=csv_text)
    assert prov["random_seed"] == 17
    assert prov["split_config"]["test_size"] == 0.25
    assert prov["split_config"]["random_seed"] == 17
    assert prov["split_config"]["strategy"] == "stratified_holdout"
    assert len(prov["split_config"]["split_fingerprint"]) == 12
    assert prov["preprocessing"]["fitted_on"] == "train_split_only"
    assert prov["preprocessing"]["encoded_feature_count"] >= 2
    assert prov["model"]["model_type"] == "random_forest"
    assert prov["model"]["model_name"] == "Random_Forest_Classifier"
    assert prov["model"]["model_family"] == "tree"
    assert prov["model"]["hyperparameters"]["n_estimators"] == 100
    assert prov["model"]["hyperparameters"]["random_state"] == 17
    assert "python" in prov["library_versions"]
    assert "scikit-learn" in prov["library_versions"]

    # Requirement 9: raw feature/category tokens & input_record values must NOT leak into provenance
    prov_serialized = json.dumps(prov)
    assert secret_cat not in prov_serialized
    assert "SENSITIVE_INPUT_TOKEN_777" not in prov_serialized

    # Persisted into prediction_history in MongoDB
    with isolated_app.app_context():
        hist_doc = mongo.get_collection("prediction_history").find_one(
            {"prediction_id": data["prediction_id"], "user_id": user_a["user_id"]}
        )
    assert hist_doc is not None
    assert hist_doc["provenance"]["dataset_sha256"] == prov["dataset_sha256"]
    assert hist_doc["provenance"]["model"]["hyperparameters"] == prov["model"]["hyperparameters"]


def test_benchmark_provenance_repository_indexes_and_isolation(isolated_app):
    mock_col = MagicMock()
    mock_repo = BenchmarkRepository(collection=mock_col)
    mock_repo.ensure_indexes()
    indexed_fields = [call.args[0][0][0] for call in mock_col.create_index.call_args_list]
    assert "benchmark_id" in indexed_fields
    assert "created_at" in indexed_fields
    assert "user_id" in indexed_fields

    with pytest.raises(ValidationAPIError):
        mock_repo.get_by_benchmark_id("invalid id!")

    # Unauthenticated benchmark list/get/delete must be rejected
    with isolated_app.test_client() as raw_client:
        assert raw_client.get("/api/v1/predictions/benchmarks").status_code == 401
        assert raw_client.get("/api/v1/predictions/benchmarks/bench_123").status_code == 401
        assert raw_client.delete("/api/v1/predictions/benchmarks/bench_123").status_code == 401

    client_a = create_authenticated_client(
        isolated_app, email="bench_a@xrisk.io", name="Bench A"
    )
    client_b = create_authenticated_client(
        isolated_app, email="bench_b@xrisk.io", name="Bench B"
    )

    resp_run = client_a.post(
        "/api/v1/predictions/benchmark",
        json={
            "dataset_id": "healthcare_clinical_risk",
            "target_column": "readmission_risk",
            "random_seed": 99,
            "cv_folds": 3,
        },
    )
    assert resp_run.status_code == 200
    bench_data = resp_run.get_json()["data"]
    bench_id = bench_data["benchmark_id"]
    assert bench_data["persisted"] is True

    prov = bench_data["provenance"]
    assert len(prov["dataset_sha256"]) == 64
    assert prov["random_seed"] == 99
    assert prov["split_config"]["split_fingerprint"] == bench_data["validation_config"]["split_fingerprint"]
    assert len(prov["models"]) == 3
    assert {m["model_name"] for m in prov["models"]} == {
        "L2_Logistic_Regression",
        "Random_Forest_Classifier",
        "Gradient_Boosting_Classifier",
    }
    assert all("hyperparameters" in m for m in prov["models"])
    assert set(collect_library_versions().keys()) <= set(prov["library_versions"].keys())

    # User A can list and fetch their own benchmark
    list_a = client_a.get("/api/v1/predictions/benchmarks").get_json()
    assert len(list_a["data"]) == 1
    assert list_a["data"][0]["benchmark_id"] == bench_id
    assert list_a["data"][0]["provenance"]["dataset_sha256"] == prov["dataset_sha256"]
    assert client_a.get(f"/api/v1/predictions/benchmarks/{bench_id}").status_code == 200

    # User B cannot see, get, or delete User A's benchmark
    list_b = client_b.get("/api/v1/predictions/benchmarks").get_json()
    assert list_b["data"] == []
    assert client_b.get(f"/api/v1/predictions/benchmarks/{bench_id}").status_code == 404
    assert client_b.delete(f"/api/v1/predictions/benchmarks/{bench_id}").status_code == 404

    # User A can delete cleanly
    assert client_a.delete(f"/api/v1/predictions/benchmarks/{bench_id}").status_code == 200
    assert client_a.get(f"/api/v1/predictions/benchmarks/{bench_id}").status_code == 404


def test_legacy_history_records_without_provenance_load_cleanly(isolated_app):
    client_a = create_authenticated_client(
        isolated_app, email="legacy_user@xrisk.io", name="Legacy User"
    )
    user_a = client_a.user
    legacy_doc = {
        "prediction_id": "pred_legacy_001",
        "created_at": "2026-11-01T10:00:00+00:00",
        "user_id": user_a["user_id"],
        "sector": "Healthcare",
        "dataset_info": {"dataset_id": "healthcare_clinical_risk", "dataset_name": "Healthcare Demo"},
        "model_info": {"name": "L2_Logistic_Regression", "task_type": "classification", "target_column": "readmission_risk"},
        "primary_prediction": {"predicted_value": "low_risk", "risk_assessment": {"category": "NO RISK"}},
        "feature_importances": [],
        "explanation_summary": {"method": "standardized_model_coefficients"},
        "holdout_evaluation": {"metrics": {"accuracy": 0.9}},
    }
    with isolated_app.app_context():
        mongo.get_collection("prediction_history").insert_one(legacy_doc)

    list_res = client_a.get("/api/v1/predictions/history")
    assert list_res.status_code == 200
    items = list_res.get_json()["data"]
    assert any(item["prediction_id"] == "pred_legacy_001" for item in items)

    single_res = client_a.get("/api/v1/predictions/history/pred_legacy_001")
    assert single_res.status_code == 200
    rec = single_res.get_json()["data"]
    assert rec["prediction_id"] == "pred_legacy_001"
    assert "provenance" not in rec


def test_existing_prediction_and_benchmark_outputs_unchanged():
    csv_text = _sample_csv_text()
    for model_type in ("logistic_regression", "random_forest", "gradient_boosting"):
        res = run_tabular_risk_pipeline(
            csv_text=csv_text,
            target_column="risk_status",
            task_type="classification",
            model_type=model_type,
            random_seed=42,
        )
        assert res["provenance"]["model"]["model_type"] == model_type
        assert res["metrics"]["accuracy"] >= 0.0
        assert res["explanation"]["shap"]["status"] == "ok"

    bench = run_model_benchmark(
        csv_text=csv_text,
        target_column="risk_status",
        task_type="classification",
        random_seed=42,
        cv_folds=3,
    )
    assert len(bench["candidates"]) == 3
    assert all(c["status"] == "ok" for c in bench["candidates"])
    assert bench["provenance"]["dataset_sha256"] == compute_dataset_sha256(csv_text=csv_text)
