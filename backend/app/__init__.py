"""
Application factory.

`create_app()` is the single entry point that assembles the Flask app:
config, logging, CORS, database, versioned API blueprints and error
handlers. Nothing here contains business logic -- it only wires
together the pieces defined elsewhere in `app/`.
"""

from flask import Flask
from werkzeug.middleware.proxy_fix import ProxyFix

from app.config import (
    get_config,
    validate_mongo_tls_and_auth_uri,
    validate_production_config,
)
from app.database import db as database
from app.database import mongo
from app.errors.handlers import register_error_handlers
from app.extensions import init_cors, init_limiter, init_security_headers
from app.utils.logging import configure_logging, register_request_logging


def create_app(config_name: str | None = None) -> Flask:
    app = Flask(__name__)

    # 1. Configuration & fail-fast production checks
    config_class = get_config(config_name)
    app.config.from_object(config_class)
    validate_production_config(app)

    if app.config.get("ENV") == "production":
        # Honor Railway / reverse-proxy headers so rate limiting isolates real client IPs
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_port=1)

    # 2. Logging (structured, request-scoped)
    configure_logging(app)
    register_request_logging(app)

    # 3. CORS, security headers & rate limiting
    init_cors(app)
    init_security_headers(app)
    init_limiter(app)

    # 4. Database
    database.init_app(app)
    mongo.init_app(app)

    # 5. Versioned API blueprints
    from app.api.v1 import create_v1_blueprint

    app.register_blueprint(create_v1_blueprint(), url_prefix=app.config["API_PREFIX"])

    # 6. Centralized error handling (registered last so it wraps everything above)
    register_error_handlers(app)

    app.logger.info("XRisk backend started in '%s' mode", app.config["ENV"])
    if app.config.get("ENV") == "production" and not app.config.get(
        "MONGO_REQUIRE_AUTH_AND_TLS"
    ):
        mongo_issues = validate_mongo_tls_and_auth_uri(
            app.config.get("MONGO_URI"),
            tls_enabled=bool(app.config.get("MONGO_TLS")),
        )
        if mongo_issues:
            app.logger.warning(
                "Production MongoDB auth/TLS notice: %s (set MONGO_REQUIRE_AUTH_AND_TLS=true to enforce fail-fast).",
                " ".join(mongo_issues),
            )

    return app
