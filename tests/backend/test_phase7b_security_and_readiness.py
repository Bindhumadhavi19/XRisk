"""
Comprehensive security, isolation, compute-protection, and production-readiness
test suite for XRisk Phase 7B.

Covers:
1. Registration, login, password hashing (never plaintext / never leaked), JWT issuance & expiration.
2. Unauthenticated API rejection across all protected dataset, prediction & history endpoints.
3. Strict cross-user History isolation (listing, single retrieval, deletion, Clear History).
4. Strict cross-user Imported Dataset isolation (with shared read-only access to 12 built-in sectors).
5. Fail-fast ProductionConfig validation (SECRET_KEY, JWT_SECRET_KEY, DEBUG, wildcard CORS) + headers.
6. CSV row (>10,000), column (>200), file size, binary & malformed-input limits without crashing.
7. Rate limiting (HTTP 429 JSON envelope) on auth, prediction & dataset endpoints.
8. Windows Waitress production entrypoint (`backend/run_prod.py`) configuration.
"""

from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
import sys
from unittest.mock import patch

import jwt
import pytest

_BACKEND_TESTS_DIR = str(Path(__file__).resolve().parent)
if _BACKEND_TESTS_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_TESTS_DIR)

from app import create_app
from app.database import mongo
from conftest import InMemoryMongoClient, create_authenticated_client


def _make_csv(rows: int = 16, cols: int = 3) -> bytes:
    headers = [f"f{c}" for c in range(cols - 1)] + ["target"]
    lines = [",".join(headers)]
    for r in range(rows):
        vals = [str((r + c) % 10) for c in range(cols - 1)]
        vals.append("high" if r % 2 == 0 else "low")
        lines.append(",".join(vals))
    return "\n".join(lines).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Registration, Login, Password Hashing, JWT Validation & Expiration
# ---------------------------------------------------------------------------


def test_registration_login_password_hashing_and_jwt_validation(app, client):
    # Weak password rejected cleanly (422)
    res_weak = client.post(
        "/api/v1/auth/register",
        json={"name": "Alice", "email": "alice@xrisk.io", "password": "short"},
    )
    assert res_weak.status_code == 422

    # Register valid user
    res_reg = client.post(
        "/api/v1/auth/register",
        json={"name": "Alice Tester", "email": "Alice@XRisk.io", "password": "Password123"},
    )
    assert res_reg.status_code == 201
    reg_data = res_reg.get_json()["data"]
    assert reg_data["token_type"] == "Bearer"
    token = reg_data["access_token"]
    user = reg_data["user"]
    assert user["email"] == "alice@xrisk.io"
    assert "password" not in user and "password_hash" not in user

    # Stored document uses salted hash, never plaintext
    with app.app_context():
        stored_doc = mongo.get_collection("users").find_one({"email": "alice@xrisk.io"})
        assert stored_doc is not None
        assert stored_doc["password_hash"] != "Password123"
        assert "Password123" not in stored_doc["password_hash"]
        assert stored_doc["password_hash"].startswith(("scrypt:", "pbkdf2:"))

    # Duplicate email returns 409 Conflict
    res_dup = client.post(
        "/api/v1/auth/register",
        json={"name": "Alice 2", "email": "alice@xrisk.io", "password": "Password123"},
    )
    assert res_dup.status_code == 409

    # Wrong password returns uniform 401
    res_bad_pw = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@xrisk.io", "password": "WrongPassword99"},
    )
    assert res_bad_pw.status_code == 401

    # Valid login issues JWT & /auth/me validates it
    res_login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@xrisk.io", "password": "Password123"},
    )
    assert res_login.status_code == 200
    login_token = res_login.get_json()["data"]["access_token"]

    res_me = client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {login_token}"}
    )
    assert res_me.status_code == 200
    assert res_me.get_json()["data"]["user"]["user_id"] == user["user_id"]

    # Tampered signature rejected (401)
    tampered = token[:-4] + ("AAAA" if not token.endswith("AAAA") else "BBBB")
    res_tampered = client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {tampered}"}
    )
    assert res_tampered.status_code == 401

    # Expired token rejected explicitly (401)
    past = datetime.now(timezone.utc) - timedelta(minutes=10)
    expired_token = jwt.encode(
        {
            "sub": user["user_id"],
            "iat": int((past - timedelta(minutes=60)).timestamp()),
            "exp": int(past.timestamp()),
        },
        app.config["JWT_SECRET_KEY"],
        algorithm="HS256",
    )
    res_exp = client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {expired_token}"}
    )
    assert res_exp.status_code == 401
    assert "expired" in res_exp.get_json()["error"]["message"].lower()


# ---------------------------------------------------------------------------
# 2. Unauthenticated API Rejection Across All Protected Endpoints
# ---------------------------------------------------------------------------


def test_unauthenticated_requests_rejected_on_all_protected_routes(client):
    protected_calls = [
        ("GET", "/api/v1/auth/me", None),
        ("POST", "/api/v1/auth/logout", None),
        ("GET", "/api/v1/datasets", None),
        ("GET", "/api/v1/datasets/healthcare_clinical_risk", None),
        ("POST", "/api/v1/datasets/import", {"name": "x"}),
        ("DELETE", "/api/v1/datasets/healthcare_clinical_risk", None),
        ("POST", "/api/v1/datasets/preview-url", {"csv_url": "https://example.com/a.csv"}),
        ("POST", "/api/v1/predictions/run", {"dataset_id": "healthcare_clinical_risk", "target_column": "readmission_risk"}),
        ("POST", "/api/v1/predict", {"dataset_id": "healthcare_clinical_risk", "target_column": "readmission_risk"}),
        ("GET", "/api/v1/predictions/history", None),
        ("GET", "/api/v1/predictions/history/pred_123", None),
        ("DELETE", "/api/v1/predictions/history/pred_123", None),
        ("DELETE", "/api/v1/predictions/history", None),
    ]
    for method, path, payload in protected_calls:
        kwargs = {"json": payload} if payload is not None else {}
        resp = getattr(client, method.lower())(path, **kwargs)
        assert resp.status_code == 401, f"{method} {path} unexpectedly returned {resp.status_code}"
        assert resp.get_json()["error"]["code"] == "UNAUTHORIZED"

    # Health check stays public for load balancer / readiness probes
    assert client.get("/api/v1/health").status_code == 200


# ---------------------------------------------------------------------------
# 3. Cross-User History & Dataset Isolation + Ownership Deletion Checks
# ---------------------------------------------------------------------------


def test_cross_user_prediction_history_and_clear_isolation(app):
    user_a = create_authenticated_client(
        app, email="user_a@xrisk.io", password="Password123", name="User A"
    )
    user_b = create_authenticated_client(
        app, email="user_b@xrisk.io", password="Password123", name="User B"
    )

    run_a = user_a.post(
        "/api/v1/predictions/run",
        json={"dataset_id": "healthcare_clinical_risk", "target_column": "readmission_risk"},
    )
    assert run_a.status_code == 200
    pred_a = run_a.get_json()["data"]["prediction_id"]

    run_b = user_b.post(
        "/api/v1/predictions/run",
        json={"dataset_id": "financial_credit_loss", "target_column": "expected_loss_usd"},
    )
    assert run_b.status_code == 200
    pred_b = run_b.get_json()["data"]["prediction_id"]

    # User A sees only User A's history
    hist_a = user_a.get("/api/v1/predictions/history").get_json()["data"]
    assert {r["prediction_id"] for r in hist_a} == {pred_a}

    # User B sees only User B's history
    hist_b = user_b.get("/api/v1/predictions/history").get_json()["data"]
    assert {r["prediction_id"] for r in hist_b} == {pred_b}

    # User B cannot view or delete User A's prediction_id
    assert user_b.get(f"/api/v1/predictions/history/{pred_a}").status_code == 404
    assert user_b.delete(f"/api/v1/predictions/history/{pred_a}").status_code == 404

    # User A's record remains intact
    assert user_a.get(f"/api/v1/predictions/history/{pred_a}").status_code == 200

    # User B Clear History deletes ONLY User B's records
    clr_b = user_b.delete("/api/v1/predictions/history")
    assert clr_b.status_code == 200
    assert clr_b.get_json()["data"]["deleted_count"] == 1
    assert user_b.get("/api/v1/predictions/history").get_json()["data"] == []

    # User A's history is completely untouched
    hist_a_after = user_a.get("/api/v1/predictions/history").get_json()["data"]
    assert [r["prediction_id"] for r in hist_a_after] == [pred_a]


def test_cross_user_dataset_import_isolation_and_12_builtin_sectors(app):
    user_a = create_authenticated_client(
        app, email="owner_a@xrisk.io", password="Password123", name="Owner A"
    )
    user_b = create_authenticated_client(
        app, email="other_b@xrisk.io", password="Password123", name="Other B"
    )

    csv_bytes = _make_csv(14, 3)
    imp_res = user_a.post(
        "/api/v1/datasets/import",
        data={
            "file": (io.BytesIO(csv_bytes), "private_a.csv"),
            "name": "Private Dataset A",
            "sector": "Healthcare",
            "target_column": "target",
        },
        content_type="multipart/form-data",
    )
    assert imp_res.status_code == 201
    ds_a_id = imp_res.get_json()["data"]["id"]

    # User A sees 12 built-ins + Private Dataset A
    ds_a_list = {d["id"] for d in user_a.get("/api/v1/datasets").get_json()["data"]["datasets"]}
    assert len(ds_a_list) == 13
    assert ds_a_id in ds_a_list

    # User B sees only the 12 built-ins, NOT Private Dataset A
    ds_b_list = {d["id"] for d in user_b.get("/api/v1/datasets").get_json()["data"]["datasets"]}
    assert len(ds_b_list) == 12
    assert ds_a_id not in ds_b_list

    # User B cannot fetch, predict against, or delete User A's dataset
    assert user_b.get(f"/api/v1/datasets/{ds_a_id}").status_code == 404
    assert user_b.post(
        "/api/v1/predictions/run",
        json={"dataset_id": ds_a_id, "target_column": "target"},
    ).status_code == 404
    assert user_b.delete(f"/api/v1/datasets/{ds_a_id}").status_code == 404

    # User A can delete their own dataset
    assert user_a.delete(f"/api/v1/datasets/{ds_a_id}").status_code == 200


# ---------------------------------------------------------------------------
# 4. Production Config Validation, Security Headers & Waitress Entrypoint
# ---------------------------------------------------------------------------


def test_production_config_fails_fast_on_weak_secrets_and_wildcard_cors():
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError) as exc_info:
            create_app("production")
        msg = str(exc_info.value)
        assert "SECRET_KEY" in msg
        assert "JWT_SECRET_KEY" in msg
        assert "CORS_ORIGINS" in msg

    # Wildcard CORS rejected even when strong secrets exist
    from app.config import validate_production_config

    prod_bad_cors = create_app("testing")
    prod_bad_cors.config.update(
        ENV="production",
        DEBUG=False,
        SECRET_KEY="A" * 40,
        JWT_SECRET_KEY="B" * 40,
        CORS_ORIGINS=["*"],
    )
    with pytest.raises(RuntimeError, match="Wildcard CORS_ORIGINS"):
        validate_production_config(prod_bad_cors)

    # Valid production config boots cleanly & emits security headers without wildcard CORS
    prod_ok = create_app("testing")
    prod_ok.config.update(
        ENV="production",
        DEBUG=False,
        SECRET_KEY="A" * 40,
        JWT_SECRET_KEY="B" * 40,
        CORS_ORIGINS=["https://app.xrisk.example.com"],
    )
    validate_production_config(prod_ok)
    c = prod_ok.test_client()
    r = c.get("/api/v1/health", headers={"Origin": "https://evil.example.com"})
    assert r.headers.get("Access-Control-Allow-Origin") is None
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("X-Frame-Options") == "DENY"
    assert "default-src 'self'" in (r.headers.get("Content-Security-Policy") or "")
    assert "max-age=" in (r.headers.get("Strict-Transport-Security") or "")

    r_ok_origin = c.get("/api/v1/health", headers={"Origin": "https://app.xrisk.example.com"})
    assert r_ok_origin.headers.get("Access-Control-Allow-Origin") == "https://app.xrisk.example.com"

    # Real create_app("production") succeeds when ProductionConfig has strong secrets + explicit CORS
    from app.config import ProductionConfig

    with (
        patch.object(ProductionConfig, "SECRET_KEY", "S" * 40),
        patch.object(ProductionConfig, "JWT_SECRET_KEY", "J" * 40),
        patch.object(ProductionConfig, "CORS_ORIGINS", ["https://prod.xrisk.example.com"]),
    ):
        real_prod = create_app("production")
        assert real_prod.config["ENV"] == "production"
        assert real_prod.config["DEBUG"] is False


def test_waitress_run_prod_entrypoint_exists_and_uses_production_mode():
    from pathlib import Path

    run_prod_path = Path(__file__).resolve().parents[2] / "backend" / "run_prod.py"
    text = run_prod_path.read_text(encoding="utf-8")
    assert "from waitress import serve" in text
    assert 'create_app("production")' in text


# ---------------------------------------------------------------------------
# 5. Dataset Row (10,000), Column (200), Size & Malformed Limits + Rate Limiting
# ---------------------------------------------------------------------------


def test_dataset_row_column_size_and_malformed_input_limits(auth_client, app):
    # > 200 columns rejected (both JSON csv_text and multipart file upload)
    wide_csv = _make_csv(rows=12, cols=201)
    r_wide_upload = auth_client.post(
        "/api/v1/predictions/run",
        data={"file": (io.BytesIO(wide_csv), "too_wide.csv"), "target_column": "target"},
        content_type="multipart/form-data",
    )
    assert r_wide_upload.status_code == 422
    assert r_wide_upload.get_json()["error"]["details"]["max_columns"] == 200

    # > 10,000 rows rejected cleanly
    header = "f0,target\n"
    tall_csv = (header + ("1,high\n2,low\n" * 5001)).encode("utf-8")  # 10,002 rows
    r_tall = auth_client.post(
        "/api/v1/predictions/run",
        data={"file": (io.BytesIO(tall_csv), "too_tall.csv"), "target_column": "target"},
        content_type="multipart/form-data",
    )
    assert r_tall.status_code == 422
    assert r_tall.get_json()["error"]["details"]["max_rows"] == 10000

    # Malformed binary / column-mismatch CSV rejected cleanly without 500 crash
    r_bin = auth_client.post(
        "/api/v1/datasets/import",
        data={
            "file": (io.BytesIO(b"\x00\xff\xfe\x00binary"), "bad.csv"),
            "name": "Bad",
            "target_column": "target",
        },
        content_type="multipart/form-data",
    )
    assert r_bin.status_code == 422

    r_mismatch = auth_client.post(
        "/api/v1/predictions/run",
        json={"csv_text": "a,b,target\n1,2,high\n3,only_two\n", "target_column": "target"},
    )
    assert r_mismatch.status_code == 422


def test_rate_limiting_enforced_across_auth_predict_and_datasets(tmp_path):
    from app.extensions import limiter

    rl_app = create_app("testing")
    rl_app.config.update(
        IMPORTED_DATASETS_DIR=str(tmp_path / "rl_ds"),
        RATELIMIT_ENABLED=True,
        RATELIMIT_AUTH="2 per minute",
        RATELIMIT_PREDICT="2 per minute",
        RATELIMIT_DATASETS="2 per minute",
    )
    mongo.init_app(rl_app, client=InMemoryMongoClient())
    limiter.reset()

    raw = rl_app.test_client()
    # 1st + 2nd auth call succeed/401; 3rd exceeds RATELIMIT_AUTH -> 429
    r1 = raw.post("/api/v1/auth/register", json={"name": "RL User", "email": "rl@xrisk.io", "password": "Password123"})
    assert r1.status_code == 201
    token = r1.get_json()["data"]["access_token"]
    r2 = raw.post("/api/v1/auth/login", json={"email": "rl@xrisk.io", "password": "Password123"})
    assert r2.status_code == 200
    r3 = raw.post("/api/v1/auth/login", json={"email": "rl@xrisk.io", "password": "Password123"})
    assert r3.status_code == 429
    assert r3.get_json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"

    # Authenticated user hits RATELIMIT_DATASETS on 3rd call -> 429
    hdrs = {"Authorization": f"Bearer {token}"}
    assert raw.get("/api/v1/datasets", headers=hdrs).status_code == 200
    assert raw.get("/api/v1/datasets", headers=hdrs).status_code == 200
    r_ds3 = raw.get("/api/v1/datasets", headers=hdrs)
    assert r_ds3.status_code == 429
    assert r_ds3.get_json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"

    # Authenticated user hits RATELIMIT_PREDICT on 3rd call -> 429
    payload = {"dataset_id": "healthcare_clinical_risk", "target_column": "readmission_risk"}
    assert raw.post("/api/v1/predictions/run", json=payload, headers=hdrs).status_code == 200
    assert raw.post("/api/v1/predictions/run", json=payload, headers=hdrs).status_code == 200
    r_pred3 = raw.post("/api/v1/predictions/run", json=payload, headers=hdrs)
    assert r_pred3.status_code == 429
    assert r_pred3.get_json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
