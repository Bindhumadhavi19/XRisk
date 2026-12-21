"""
Centralized configuration management.

Configuration is loaded from environment variables (optionally via a .env
file, see run.py) so that no secrets or environment-specific values are
hard-coded in source. Never add real secret *values* here -- only the
names of the environment variables that hold them.
"""

import os
import secrets
from datetime import timedelta
from urllib.parse import parse_qs, urlparse

_WEAK_SECRET_VALUES = {
    "",
    "change-me-in-.env",
    "replace-with-a-long-random-secret",
    "replace-with-a-different-long-random-secret",
    "secret",
    "dev-secret",
    "changeme",
    "password",
}
_DEV_EPHEMERAL_SECRET = secrets.token_urlsafe(32)
_DEV_EPHEMERAL_JWT_SECRET = secrets.token_urlsafe(32)


def _read_cors_origins(default_val: str) -> list[str]:
    raw = os.environ.get("CORS_ORIGINS")
    if raw is None:
        raw = os.environ.get("CORS_ALLOWED_ORIGINS", default_val)
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


class BaseConfig:
    """Shared defaults for every environment."""

    # --- Core Flask settings -------------------------------------------------
    ENV = os.environ.get("FLASK_ENV", "production")
    DEBUG = False
    TESTING = False
    SECRET_KEY = (
        os.environ.get("SECRET_KEY")
        or os.environ.get("FLASK_SECRET_KEY")
        or ""
    )

    # --- API metadata ----------------------------------------------------------
    API_TITLE = "XRisk API"
    API_VERSION = "v1"
    API_PREFIX = f"/api/{API_VERSION}"

    # --- CORS --------------------------------------------------------------
    # Comma-separated list of allowed origins, e.g. "https://app.xrisk.io"
    CORS_ORIGINS = _read_cors_origins("")
    CORS_SUPPORTS_CREDENTIALS = (
        os.environ.get("CORS_SUPPORTS_CREDENTIALS", "false").lower() == "true"
    )

    # --- Database ------------------------------------------------------------
    # Only the connection string is read from the environment; nothing is
    # ever logged or exposed via the API.
    DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///xrisk_dev.db")
    MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
    MONGO_DB_NAME = os.environ.get("MONGO_DB_NAME", "xrisk_dev")
    MONGO_CONNECT_TIMEOUT_MS = int(os.environ.get("MONGO_CONNECT_TIMEOUT_MS", "3000"))
    MONGO_SERVER_SELECTION_TIMEOUT_MS = int(
        os.environ.get("MONGO_SERVER_SELECTION_TIMEOUT_MS", "3000")
    )
    MONGO_TLS = os.environ.get("MONGO_TLS", "false").lower() == "true"
    MONGO_TLS_CA_FILE = os.environ.get("MONGO_TLS_CA_FILE", "").strip() or None
    MONGO_TLS_CERT_KEY_FILE = (
        os.environ.get("MONGO_TLS_CERT_KEY_FILE", "").strip() or None
    )
    MONGO_REQUIRE_AUTH_AND_TLS = (
        os.environ.get("MONGO_REQUIRE_AUTH_AND_TLS", "false").lower() == "true"
    )

    # --- Auth ------------------------------------------------------------------
    JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "")
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(
        minutes=int(os.environ.get("JWT_ACCESS_TOKEN_EXPIRES_MINUTES", "60"))
    )

    # --- Rate Limiting -----------------------------------------------------
    RATELIMIT_ENABLED = os.environ.get("RATELIMIT_ENABLED", "true").lower() == "true"
    RATELIMIT_STORAGE_URI = os.environ.get("RATELIMIT_STORAGE_URI", "memory://")
    RATELIMIT_DEFAULT = os.environ.get("RATELIMIT_DEFAULT", "120 per minute")
    RATELIMIT_AUTH = os.environ.get("RATELIMIT_AUTH", "20 per minute")
    RATELIMIT_PREDICT = os.environ.get("RATELIMIT_PREDICT", "30 per minute")
    RATELIMIT_DATASETS = os.environ.get("RATELIMIT_DATASETS", "60 per minute")

    # --- Logging -----------------------------------------------------------
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
    LOG_FORMAT = os.environ.get("LOG_FORMAT", "json")  # "json" or "plain"

    # --- File Upload / ML Dataset Limits -----------------------------------
    MAX_UPLOAD_SIZE_MB = int(os.environ.get("MAX_UPLOAD_SIZE_MB", "25"))
    MAX_CONTENT_LENGTH = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    MAX_CSV_ROWS = int(os.environ.get("MAX_CSV_ROWS", "10000"))
    MAX_CSV_COLUMNS = int(os.environ.get("MAX_CSV_COLUMNS", "200"))
    ALLOWED_UPLOAD_EXTENSIONS = {
        ext.strip().lower()
        for ext in os.environ.get("ALLOWED_UPLOAD_EXTENSIONS", "csv").split(",")
        if ext.strip()
    }

    # --- XAI Resource & Stability Guardrails -------------------------------
    XAI_MAX_EXECUTION_SECONDS = float(
        os.environ.get("XAI_MAX_EXECUTION_SECONDS", "15.0")
    )
    XAI_SHAP_MAX_BACKGROUND_ROWS = int(
        os.environ.get("XAI_SHAP_MAX_BACKGROUND_ROWS", "200")
    )
    XAI_LIME_NUM_SAMPLES = int(os.environ.get("XAI_LIME_NUM_SAMPLES", "600"))
    XAI_LIME_MAX_BACKGROUND_ROWS = int(
        os.environ.get("XAI_LIME_MAX_BACKGROUND_ROWS", "1000")
    )
    XAI_STABILITY_MAX_SEEDS = int(os.environ.get("XAI_STABILITY_MAX_SEEDS", "5"))

    # Keys that must never be echoed back in any API response or debug page.
    SENSITIVE_KEYS = {
        "SECRET_KEY",
        "JWT_SECRET_KEY",
        "DATABASE_URL",
        "MONGO_URI",
        "API_KEY",
    }


class DevelopmentConfig(BaseConfig):
    ENV = "development"
    DEBUG = True
    LOG_FORMAT = os.environ.get("LOG_FORMAT", "plain")
    SECRET_KEY = (
        os.environ.get("SECRET_KEY")
        or os.environ.get("FLASK_SECRET_KEY")
        or _DEV_EPHEMERAL_SECRET
    )
    JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY") or _DEV_EPHEMERAL_JWT_SECRET
    CORS_ORIGINS = _read_cors_origins("http://127.0.0.1:5173,http://localhost:5173")


class TestingConfig(BaseConfig):
    ENV = "testing"
    TESTING = True
    DEBUG = True
    SECRET_KEY = (
        os.environ.get("SECRET_KEY")
        or os.environ.get("FLASK_SECRET_KEY")
        or _DEV_EPHEMERAL_SECRET
    )
    JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY") or _DEV_EPHEMERAL_JWT_SECRET
    CORS_ORIGINS = _read_cors_origins("http://127.0.0.1:5173,http://localhost:5173")
    DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "sqlite:///:memory:")
    MONGO_URI = os.environ.get(
        "TEST_MONGO_URI", os.environ.get("MONGO_URI", "mongodb://localhost:27017")
    )
    MONGO_DB_NAME = os.environ.get("TEST_MONGO_DB_NAME", "xrisk_test")


class ProductionConfig(BaseConfig):
    ENV = "production"
    DEBUG = False
    TESTING = False
    CORS_ORIGINS = _read_cors_origins("")


def _is_weak_secret(val: str | None) -> bool:
    if not isinstance(val, str):
        return True
    cleaned = val.strip()
    if len(cleaned) < 32:
        return True
    if cleaned.lower() in _WEAK_SECRET_VALUES:
        return True
    return False


def _is_valid_cors_origin(origin: str) -> bool:
    """Validate that a production CORS origin is an explicit http(s) scheme+host."""
    if not isinstance(origin, str):
        return False
    cleaned = origin.strip()
    if not cleaned or cleaned == "*" or cleaned.lower() == "null" or "*" in cleaned:
        return False
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    if parsed.path not in {"", "/"} or parsed.params or parsed.query or parsed.fragment:
        return False
    return True


def validate_mongo_tls_and_auth_uri(
    uri: str | None, tls_enabled: bool = False
) -> list[str]:
    """Return validation issues if a MongoDB URI lacks authentication or TLS."""
    issues: list[str] = []
    if not isinstance(uri, str) or not uri.strip():
        return ["MONGO_URI must be configured."]

    cleaned = uri.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"mongodb", "mongodb+srv"}:
        issues.append("MONGO_URI must use the 'mongodb://' or 'mongodb+srv://' scheme.")
        return issues

    if not parsed.username or parsed.password is None or parsed.password == "":
        issues.append(
            "MONGO_URI must include explicit authentication credentials in production."
        )

    query_params = {k.lower(): [v.lower() for v in vals] for k, vals in parse_qs(parsed.query).items()}
    if any(val in {"1", "true"} for val in query_params.get("tlsallowinvalidcertificates", [])):
        issues.append("MONGO_URI must not set tlsAllowInvalidCertificates=true in production.")

    tls_disabled_in_uri = any(
        val in {"0", "false"} for val in query_params.get("tls", []) + query_params.get("ssl", [])
    )
    tls_enabled_in_uri = (
        parsed.scheme == "mongodb+srv"
        or any(
            val in {"1", "true"}
            for val in query_params.get("tls", []) + query_params.get("ssl", [])
        )
    )
    if tls_disabled_in_uri or not (tls_enabled_in_uri or tls_enabled):
        issues.append(
            "Production MongoDB must enable TLS (mongodb+srv://, ?tls=true, or MONGO_TLS=true)."
        )

    return issues


def validate_production_config(app) -> None:
    """Fail fast on startup if production configuration contains weak defaults."""
    if app.config.get("ENV") != "production":
        return

    errors: list[str] = []
    if app.config.get("DEBUG"):
        errors.append("DEBUG must be False in production.")

    secret_key = app.config.get("SECRET_KEY")
    jwt_secret_key = app.config.get("JWT_SECRET_KEY")

    if _is_weak_secret(secret_key):
        errors.append(
            "SECRET_KEY must be set to a strong random value (>= 32 characters) in production."
        )

    if _is_weak_secret(jwt_secret_key):
        errors.append(
            "JWT_SECRET_KEY must be set to a strong random value (>= 32 characters) in production."
        )
    elif isinstance(secret_key, str) and isinstance(jwt_secret_key, str) and secret_key.strip() == jwt_secret_key.strip():
        errors.append("JWT_SECRET_KEY must be distinct from SECRET_KEY in production.")

    cors_origins = app.config.get("CORS_ORIGINS") or []
    if not cors_origins:
        errors.append(
            "CORS_ORIGINS must explicitly specify at least one allowed origin in production."
        )
    elif "*" in cors_origins:
        errors.append("Wildcard CORS_ORIGINS='*' is forbidden in production.")
    else:
        invalid_origins = [origin for origin in cors_origins if not _is_valid_cors_origin(origin)]
        if invalid_origins:
            errors.append(
                "CORS_ORIGINS contains invalid or wildcard origin entries in production: "
                + ", ".join(invalid_origins)
            )

    ca_file = app.config.get("MONGO_TLS_CA_FILE")
    if ca_file and not os.path.isfile(ca_file):
        errors.append(f"MONGO_TLS_CA_FILE does not exist: {ca_file}")

    cert_file = app.config.get("MONGO_TLS_CERT_KEY_FILE")
    if cert_file and not os.path.isfile(cert_file):
        errors.append(f"MONGO_TLS_CERT_KEY_FILE does not exist: {cert_file}")

    if app.config.get("MONGO_REQUIRE_AUTH_AND_TLS"):
        errors.extend(
            validate_mongo_tls_and_auth_uri(
                app.config.get("MONGO_URI"),
                tls_enabled=bool(app.config.get("MONGO_TLS")),
            )
        )

    if errors:
        raise RuntimeError(
            "Invalid XRisk production configuration: " + " ".join(errors)
        )


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(config_name: str | None = None):
    """Resolve a config class from a name, defaulting to FLASK_ENV / production."""
    config_name = config_name or os.environ.get("FLASK_ENV", "production")
    return CONFIG_MAP.get(config_name, ProductionConfig)
