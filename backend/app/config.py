"""
Centralized configuration management.

Configuration is loaded from environment variables (optionally via a .env
file, see run.py) so that no secrets or environment-specific values are
hard-coded in source. Never add real secret *values* here -- only the
names of the environment variables that hold them.
"""

import os
from datetime import timedelta


class BaseConfig:
    """Shared defaults for every environment."""

    # --- Core Flask settings -------------------------------------------------
    ENV = os.environ.get("FLASK_ENV", "production")
    DEBUG = False
    TESTING = False
    SECRET_KEY = os.environ.get("SECRET_KEY", "change-me-in-.env")

    # --- API metadata ----------------------------------------------------------
    API_TITLE = "XRisk API"
    API_VERSION = "v1"
    API_PREFIX = f"/api/{API_VERSION}"

    # --- CORS --------------------------------------------------------------
    # Comma-separated list of allowed origins, e.g. "https://app.xrisk.io,https://staging.xrisk.io"
    CORS_ORIGINS = [
        origin.strip()
        for origin in os.environ.get("CORS_ORIGINS", "*").split(",")
        if origin.strip()
    ]
    CORS_SUPPORTS_CREDENTIALS = (
        os.environ.get("CORS_SUPPORTS_CREDENTIALS", "false").lower() == "true"
    )

    # --- Database ------------------------------------------------------------
    # Only the connection string is read from the environment; nothing is
    # ever logged or exposed via the API.
    DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///xrisk_dev.db")

    # --- Auth ------------------------------------------------------------------
    JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "change-me-in-.env")
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(
        minutes=int(os.environ.get("JWT_ACCESS_TOKEN_EXPIRES_MINUTES", "60"))
    )

    # --- Logging -----------------------------------------------------------
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
    LOG_FORMAT = os.environ.get("LOG_FORMAT", "json")  # "json" or "plain"

    # Keys that must never be echoed back in any API response or debug page.
    SENSITIVE_KEYS = {
        "SECRET_KEY",
        "JWT_SECRET_KEY",
        "DATABASE_URL",
        "API_KEY",
    }


class DevelopmentConfig(BaseConfig):
    ENV = "development"
    DEBUG = True
    LOG_FORMAT = os.environ.get("LOG_FORMAT", "plain")


class TestingConfig(BaseConfig):
    ENV = "testing"
    TESTING = True
    DEBUG = True
    DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "sqlite:///:memory:")


class ProductionConfig(BaseConfig):
    ENV = "production"
    DEBUG = False


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(config_name: str | None = None):
    """Resolve a config class from a name, defaulting to FLASK_ENV / production."""
    config_name = config_name or os.environ.get("FLASK_ENV", "production")
    return CONFIG_MAP.get(config_name, ProductionConfig)
