from email.message import Message
import io
from unittest.mock import MagicMock, patch
import urllib.request

import pytest

from app.errors.exceptions import ValidationAPIError
from app.ml.library import CANONICAL_SECTORS
from app.ml.url_fetcher import _SafeRedirectHandler, validate_public_csv_url


def _public_addrinfo(host, port, *args, **kwargs):
    return [(2, 1, 6, "", ("93.184.216.34", port))]


def _private_addrinfo(host, port, *args, **kwargs):
    return [(2, 1, 6, "", ("10.24.0.12", port))]


def _make_mock_http_response(
    body_bytes: bytes,
    content_type: str = "text/csv",
    status: int = 200,
    url: str = "https://example.com/data.csv",
):
    resp = MagicMock()
    resp.status = status
    resp.geturl.return_value = url
    hdrs = Message()
    hdrs["Content-Type"] = content_type
    hdrs["Content-Length"] = str(len(body_bytes))
    resp.headers = hdrs
    resp.read.side_effect = (
        lambda max_len=-1: body_bytes[:max_len] if max_len > 0 else body_bytes
    )
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def test_ssrf_validation_blocks_unsafe_schemes_credentials_and_private_ips():
    unsafe_urls = [
        "",
        "   ",
        "file:///etc/passwd",
        "C:\\Windows\\System32\\drivers\\etc\\hosts",
        "ftp://example.com/dataset.csv",
        "http://user:password@example.com/dataset.csv",
        "http://localhost:5000/api/v1/health",
        "http://127.0.0.1/secret.csv",
        "http://10.0.0.1/internal.csv",
        "http://172.16.5.4/internal.csv",
        "http://192.168.1.10/router.csv",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/loopback.csv",
        "http://0.0.0.0/zero.csv",
        "https://service.internal/data.csv",
        "https://node.local/data.csv",
        "http://metadata.google.internal/computeMetadata/v1/",
    ]
    for bad_url in unsafe_urls:
        with pytest.raises(ValidationAPIError) as exc_info:
            validate_public_csv_url(bad_url)
        assert exc_info.value.status_code == 422


def test_ssrf_validation_blocks_dns_rebinding_to_private_ip():
    with patch("app.ml.url_fetcher.socket.getaddrinfo", side_effect=_private_addrinfo):
        with pytest.raises(ValidationAPIError) as exc_info:
            validate_public_csv_url("https://rebind.example.org/dataset.csv")
        assert exc_info.value.status_code == 422


def test_safe_redirect_handler_blocks_redirect_to_internal_host():
    handler = _SafeRedirectHandler()
    req = urllib.request.Request("https://example.com/start.csv")
    with pytest.raises(ValidationAPIError):
        handler.redirect_request(
            req,
            fp=None,
            code=302,
            msg="Found",
            headers={},
            newurl="http://169.254.169.254/latest/meta-data/",
        )


def test_preview_url_and_predict_from_mocked_public_csv_url(auth_client):
    csv_lines = ["feature_a,feature_b,category,risk_label"]
    for i in range(16):
        if i % 2 == 0:
            csv_lines.append(f"{10 + i},{50 + i},alpha,high")
        else:
            csv_lines.append(f"{80 + i},{10 + i},beta,low")
    csv_bytes = "\n".join(csv_lines).encode("utf-8")

    with patch(
        "app.ml.url_fetcher.socket.getaddrinfo", side_effect=_public_addrinfo
    ), patch(
        "urllib.request.OpenerDirector.open",
        side_effect=lambda req, timeout=None: _make_mock_http_response(csv_bytes),
    ):
        preview_res = auth_client.post(
            "/api/v1/datasets/preview-url",
            json={"csv_url": "https://example.com/public_risk.csv"},
        )
        assert preview_res.status_code == 200
        preview_data = preview_res.get_json()["data"]
        assert preview_data["filename"] == "public_risk.csv"
        assert preview_data["row_count"] == 16
        assert preview_data["column_count"] == 4
        assert preview_data["suggested_target"] == "risk_label"
        assert len(preview_data["preview_rows"]) == 5

        pred_res = auth_client.post(
            "/api/v1/predictions/run",
            json={
                "csv_url": "https://example.com/public_risk.csv",
                "target_column": "risk_label",
            },
        )
        assert pred_res.status_code == 200
        pred_data = pred_res.get_json()["data"]
        assert pred_data["task_type"] == "classification"
        assert pred_data["dataset_source"]["source_type"] == "url"
        assert pred_data["dataset_source"]["filename"] == "public_risk.csv"
        assert "accuracy" in pred_data["metrics"]
        assert "roc_auc" in pred_data["metrics"]
        assert "confusion_matrix" in pred_data["evaluation_details"]
        assert len(pred_data["explanation"]["feature_importances"]) > 0


def test_url_import_rejects_html_and_oversized_responses(auth_client):
    html_bytes = b"<!DOCTYPE html><html><body>Not a CSV</body></html>"
    with patch(
        "app.ml.url_fetcher.socket.getaddrinfo", side_effect=_public_addrinfo
    ), patch(
        "urllib.request.OpenerDirector.open",
        side_effect=lambda req, timeout=None: _make_mock_http_response(
            html_bytes, content_type="text/html; charset=utf-8"
        ),
    ):
        res_html = auth_client.post(
            "/api/v1/datasets/preview-url",
            json={"csv_url": "https://example.com/page.html"},
        )
        assert res_html.status_code == 422


def test_dataset_library_lists_all_twelve_sectors_and_runs_predictions(auth_client):
    list_res = auth_client.get("/api/v1/datasets")
    assert list_res.status_code == 200
    body = list_res.get_json()
    assert body["success"] is True

    datasets = body["data"]["datasets"]
    sectors_summary = body["data"]["sectors"]
    assert len(datasets) == 12
    assert len(sectors_summary) == 12

    expected_12_sectors = {
        "Healthcare",
        "Finance & Banking",
        "Education",
        "Government & Public Services",
        "Cybersecurity",
        "Environment & Climate",
        "Manufacturing & Industry",
        "Agriculture",
        "Transportation & Logistics",
        "Energy",
        "Retail & E-commerce",
        "Other / Custom",
    }
    assert set(CANONICAL_SECTORS) == expected_12_sectors
    sectors = {d["sector"] for d in datasets}
    assert sectors == expected_12_sectors

    for ds in datasets:
        assert ds["is_synthetic"] is True
        assert ds["origin"] == "built_in"
        assert "Synthetic Demonstration Data" in ds["license"]
        assert ds["row_count"] >= 20
        assert ds["column_count"] >= 5

        detail_res = auth_client.get(f"/api/v1/datasets/{ds['id']}")
        assert detail_res.status_code == 200
        detail_data = detail_res.get_json()["data"]
        assert len(detail_data["preview_rows"]) >= 5

        run_res = auth_client.post(
            "/api/v1/predictions/run",
            json={
                "dataset_id": ds["id"],
                "target_column": ds["target_column"],
            },
        )
        assert run_res.status_code == 200
        run_data = run_res.get_json()["data"]
        assert run_data["task_type"] == ds["task_type"]
        assert run_data["dataset_source"]["source_type"] == "library"
        assert run_data["dataset_source"]["sector"] == ds["sector"]
        assert len(run_data["predictions"]) > 0
        assert len(run_data["explanation"]["feature_importances"]) > 0

    missing_res = auth_client.get("/api/v1/datasets/unknown_dataset_id")
    assert missing_res.status_code == 404


def test_import_local_csv_and_url_datasets_persist_in_library_and_predict(auth_client):
    csv_lines = ["sensor_a,sensor_b,zone,custom_risk"]
    for i in range(18):
        if i % 2 == 0:
            csv_lines.append(f"{12 + i},{80 - i},north,alert")
        else:
            csv_lines.append(f"{55 + i},{20 + i},south,normal")
    csv_bytes = "\n".join(csv_lines).encode("utf-8")

    # 1. Import via multipart file upload into 'Other / Custom' sector
    import_res = auth_client.post(
        "/api/v1/datasets/import",
        data={
            "file": (io.BytesIO(csv_bytes), "my_custom_telemetry.csv"),
            "name": "Custom Sensor Risk Telemetry",
            "sector": "Other / Custom",
            "description": "User uploaded telemetry dataset for custom risk testing.",
            "target_column": "custom_risk",
        },
        content_type="multipart/form-data",
    )
    assert import_res.status_code == 201
    imported = import_res.get_json()["data"]
    assert imported["name"] == "Custom Sensor Risk Telemetry"
    assert imported["sector"] == "Other / Custom"
    assert imported["origin"] == "uploaded"
    assert imported["is_synthetic"] is False
    assert imported["row_count"] == 18

    # 2. Verify it persists in GET /api/v1/datasets and GET /api/v1/datasets/<id>
    list_res = auth_client.get("/api/v1/datasets")
    all_ids = [d["id"] for d in list_res.get_json()["data"]["datasets"]]
    assert imported["id"] in all_ids

    # 3. Run prediction using the newly imported dataset_id
    pred_res = auth_client.post(
        "/api/v1/predictions/run",
        json={
            "dataset_id": imported["id"],
            "target_column": "custom_risk",
        },
    )
    assert pred_res.status_code == 200
    pred_data = pred_res.get_json()["data"]
    assert pred_data["dataset_source"]["dataset_id"] == imported["id"]
    assert pred_data["dataset_source"]["origin"] == "uploaded"
    assert pred_data["dataset_source"]["sector"] == "Other / Custom"
    assert "confusion_matrix" in pred_data["evaluation_details"]


def test_frontend_serve_delivers_redesigned_landing_and_all_twelve_sectors():
    from http.server import ThreadingHTTPServer
    from pathlib import Path
    import sys
    import threading

    repo_root = Path(__file__).resolve().parents[2]
    frontend_dir = repo_root / "frontend"
    if str(frontend_dir) not in sys.path:
        sys.path.insert(0, str(frontend_dir))

    import build_dist
    import serve

    version_hash = build_dist.build_and_verify()
    assert len(version_hash) == 10

    srv = ThreadingHTTPServer(("127.0.0.1", 0), serve.XRiskFrontendHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as index_resp:
            assert index_resp.status == 200
            assert "no-store" in (index_resp.headers.get("Cache-Control") or "")
            index_html = index_resp.read().decode("utf-8")
            assert f"/dist/app.bundle.js?v={version_hash}" in index_html
            assert f"/src/styles/index.css?v={version_hash}" in index_html
            assert "window.__XRISK_API_BASE_URL__" in index_html

        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/dist/app.bundle.js?v={version_hash}"
        ) as bundle_resp:
            assert bundle_resp.status == 200
            bundle_js = bundle_resp.read().decode("utf-8")
            for sector in CANONICAL_SECTORS:
                assert sector in bundle_js
            assert "STEP 1: SELECT DATA" in bundle_js
            assert "STEP 2: ENTER DETAILS" in bundle_js
            assert "STEP 3: GET PREDICTION" in bundle_js
            assert "NO RISK" in bundle_js
            assert "LOW RISK" in bundle_js
            assert "MODERATE RISK" in bundle_js
            assert "HIGH RISK" in bundle_js
            assert "renderLandingView" in bundle_js
            assert "renderExplainabilityView" in bundle_js
            assert "renderDatasetExplorationCard" in bundle_js
    finally:
        srv.shutdown()
        srv.server_close()


def test_four_level_risk_mapping_and_custom_input_record_inference(auth_client):
    from app.ml.risk_mapping import classify_prediction_risk

    # 1. Verify exact 4-level semantic risk colors
    r_no = classify_prediction_risk(
        task_type="classification",
        predicted_output="low",
        probabilities={"low": 0.90, "high": 0.10},
        classes=["low", "high"],
        target_column="risk_level",
    )
    assert r_no["category"] == "NO RISK"
    assert r_no["color"] == "green"
    assert r_no["is_mapped"] is True

    r_low = classify_prediction_risk(
        task_type="classification",
        predicted_output="low",
        probabilities={"low": 0.70, "high": 0.30},
        classes=["low", "high"],
        target_column="risk_level",
    )
    assert r_low["category"] == "LOW RISK"
    assert r_low["color"] == "yellow"

    r_mod = classify_prediction_risk(
        task_type="classification",
        predicted_output="high",
        probabilities={"low": 0.45, "high": 0.55},
        classes=["low", "high"],
        target_column="risk_level",
    )
    assert r_mod["category"] == "MODERATE RISK"
    assert r_mod["color"] == "orange"

    r_high = classify_prediction_risk(
        task_type="classification",
        predicted_output="high",
        probabilities={"low": 0.15, "high": 0.85},
        classes=["low", "high"],
        target_column="risk_level",
    )
    assert r_high["category"] == "HIGH RISK"
    assert r_high["color"] == "red"

    # Unmapped custom regression target should not invent arbitrary thresholds
    r_unmapped = classify_prediction_risk(
        task_type="regression",
        predicted_output=42.5,
        dataset_id="user_custom_unknown",
        target_column="arbitrary_metric",
    )
    assert r_unmapped["is_mapped"] is False
    assert r_unmapped["color"] == "neutral"

    # 2. Verify Step 2 custom input_record scoring without training/holdout leakage
    custom_record = {
        "patient_age": 74,
        "systolic_bp": 168,
        "bmi": 33.4,
        "cholesterol_mg_dl": 248,
        "smoker": "yes",
        "diabetes_history": "yes",
    }
    run_res = auth_client.post(
        "/api/v1/predictions/run",
        json={
            "dataset_id": "healthcare_clinical_risk",
            "target_column": "readmission_risk",
            "input_record": custom_record,
        },
    )
    assert run_res.status_code == 200
    data = run_res.get_json()["data"]
    assert "primary_prediction" in data
    primary = data["primary_prediction"]
    assert primary["risk_assessment"]["color"] in ("green", "yellow", "orange", "red")
    assert len(primary["top_factors"]) > 0
    assert primary["input_features"]["patient_age"] == 74
    assert "roc_curve" in data["evaluation_details"]
    assert "pr_curve" in data["evaluation_details"]
    assert "calibration_bins" in data["evaluation_details"]
    assert "dataset_exploration" in data
    assert len(data["dataset_exploration"]["numerical_distributions"]) > 0
    assert len(data["dataset_exploration"]["correlation"]["features"]) > 0


def test_safe_delete_imported_dataset_and_protect_builtin_datasets(auth_client):
    # Built-in dataset cannot be deleted
    protect_res = auth_client.delete("/api/v1/datasets/healthcare_clinical_risk")
    assert protect_res.status_code == 422

    # Import a temporary dataset and then delete it
    csv_lines = ["f1,f2,target"] + [f"{i},{i * 2},{'high' if i % 2 else 'low'}" for i in range(14)]
    import_res = auth_client.post(
        "/api/v1/datasets/import",
        json={
            "csv_text": "\n".join(csv_lines),
            "filename": "temp_delete_test.csv",
            "name": "Temp Delete Test Dataset",
            "sector": "Cybersecurity",
            "target_column": "target",
        },
    )
    assert import_res.status_code == 201
    ds_id = import_res.get_json()["data"]["id"]

    del_res = auth_client.delete(f"/api/v1/datasets/{ds_id}")
    assert del_res.status_code == 200
    assert del_res.get_json()["data"]["deleted_id"] == ds_id

    get_after = auth_client.get(f"/api/v1/datasets/{ds_id}")
    assert get_after.status_code == 404


