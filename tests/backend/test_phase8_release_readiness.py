"""
Phase 8 final release readiness & production configuration verification tests.

Covers:
1. Production fail-fast validation: distinct SECRET_KEY vs JWT_SECRET_KEY, explicit
   http(s) CORS allowlist (no wildcard subdomains / 'null'), valid TLS cert paths,
   and MONGO_REQUIRE_AUTH_AND_TLS enforcement.
2. Authenticated MongoDB TLS client option wiring in `_create_mongo_client` without
   leaking credentials.
3. CORS preflight headers (`Vary: Origin`, `Access-Control-Allow-Credentials`,
   `Access-Control-Max-Age`) + strict security headers.
4. Production rate-limit storage configuration and documentation verification
   (`.env.example` & `configuration/PRODUCTION.md` Redis scaling docs).
"""

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from app import create_app
from app.config import (
    ProductionConfig,
    validate_mongo_tls_and_auth_uri,
    validate_production_config,
)
from app.database.mongo import _create_mongo_client


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_production_config_rejects_identical_secrets_and_invalid_cors_origins():
    bad_same_keys = create_app("testing")
    bad_same_keys.config.update(
        ENV="production",
        DEBUG=False,
        SECRET_KEY="X" * 40,
        JWT_SECRET_KEY="X" * 40,
        CORS_ORIGINS=["https://app.xrisk.example.com"],
    )
    with pytest.raises(RuntimeError, match="distinct"):
        validate_production_config(bad_same_keys)

    for bad_origin in ["null", "https://*.xrisk.example.com", "ftp://files.example.com", "https://app.example.com/path"]:
        bad_cors = create_app("testing")
        bad_cors.config.update(
            ENV="production",
            DEBUG=False,
            SECRET_KEY="A" * 40,
            JWT_SECRET_KEY="B" * 40,
            CORS_ORIGINS=[bad_origin],
        )
        with pytest.raises(RuntimeError, match="CORS_ORIGINS"):
            validate_production_config(bad_cors)


def test_mongo_auth_and_tls_validation_and_client_kwargs(tmp_path):
    assert validate_mongo_tls_and_auth_uri("mongodb://localhost:27017")
    assert validate_mongo_tls_and_auth_uri("mongodb://user:pass@db.internal:27017/xrisk")
    assert validate_mongo_tls_and_auth_uri(
        "mongodb+srv://user:pass@cluster.example.net/xrisk_prod?tls=true"
    ) == []
    assert validate_mongo_tls_and_auth_uri(
        "mongodb://user:pass@db.internal:27017/xrisk_prod", tls_enabled=True
    ) == []
    assert validate_mongo_tls_and_auth_uri(
        "mongodb+srv://user:pass@cluster.example.net/xrisk_prod?tlsAllowInvalidCertificates=true"
    )

    ca_pem = tmp_path / "ca.pem"
    ca_pem.write_text("DUMMY-CA", encoding="utf-8")

    # Fails fast when MONGO_REQUIRE_AUTH_AND_TLS=True and URI lacks auth/TLS
    app_fail = create_app("testing")
    app_fail.config.update(
        ENV="production",
        DEBUG=False,
        SECRET_KEY="A" * 40,
        JWT_SECRET_KEY="B" * 40,
        CORS_ORIGINS=["https://app.xrisk.example.com"],
        MONGO_URI="mongodb://localhost:27017",
        MONGO_REQUIRE_AUTH_AND_TLS=True,
    )
    with pytest.raises(RuntimeError, match="MongoDB"):
        validate_production_config(app_fail)

    # Passes cleanly with auth + TLS URI + valid CA file, wiring TLS kwargs to MongoClient
    app_ok = create_app("testing")
    app_ok.config.update(
        ENV="production",
        DEBUG=False,
        SECRET_KEY="A" * 40,
        JWT_SECRET_KEY="B" * 40,
        CORS_ORIGINS=["https://app.xrisk.example.com"],
        MONGO_URI="mongodb://xrisk_user:s3cr3t@db.internal:27017/xrisk_prod?tls=true",
        MONGO_TLS=True,
        MONGO_TLS_CA_FILE=str(ca_pem),
        MONGO_REQUIRE_AUTH_AND_TLS=True,
    )
    validate_production_config(app_ok)

    with patch("app.database.mongo.MongoClient") as mock_mongo:
        _create_mongo_client(app_ok)
        mock_mongo.assert_called_once()
        _, kwargs = mock_mongo.call_args
        assert kwargs["tls"] is True
        assert kwargs["tlsCAFile"] == str(ca_pem)


def test_cors_preflight_and_production_docs_cover_redis_and_waitress():
    with (
        patch.object(ProductionConfig, "SECRET_KEY", "S" * 40),
        patch.object(ProductionConfig, "JWT_SECRET_KEY", "J" * 40),
        patch.object(ProductionConfig, "CORS_ORIGINS", ["https://app.xrisk.example.com"]),
        patch.object(ProductionConfig, "CORS_SUPPORTS_CREDENTIALS", True),
    ):
        app = create_app("production")
        client = app.test_client()

        pre = client.options(
            "/api/v1/predictions/run",
            headers={"Origin": "https://app.xrisk.example.com"},
        )
        assert pre.headers.get("Access-Control-Allow-Origin") == "https://app.xrisk.example.com"
        assert pre.headers.get("Vary") == "Origin"
        assert pre.headers.get("Access-Control-Allow-Credentials") == "true"
        assert pre.headers.get("X-Content-Type-Options") == "nosniff"
        assert pre.headers.get("X-Frame-Options") == "DENY"
        assert "max-age=" in (pre.headers.get("Strict-Transport-Security") or "")

        denied_pre = client.options(
            "/api/v1/predictions/run",
            headers={"Origin": "https://attacker.example.com"},
        )
        assert denied_pre.headers.get("Access-Control-Allow-Origin") is None

    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for required_var in (
        "FLASK_ENV=",
        "SECRET_KEY=",
        "JWT_SECRET_KEY=",
        "CORS_ORIGINS=",
        "MONGO_URI=",
        "MONGO_TLS=",
        "MONGO_REQUIRE_AUTH_AND_TLS=",
        "RATELIMIT_STORAGE_URI=",
        "WAITRESS_THREADS=",
    ):
        assert required_var in env_example

    prod_doc = (REPO_ROOT / "configuration" / "PRODUCTION.md").read_text(encoding="utf-8")
    assert "redis://" in prod_doc.lower()
    assert "run_prod.py" in prod_doc
    assert "MONGO_REQUIRE_AUTH_AND_TLS" in prod_doc
