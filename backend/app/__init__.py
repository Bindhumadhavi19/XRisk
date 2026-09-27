"""
Application factory.

`create_app()` is the single entry point that assembles the Flask app:
config, logging, CORS, database, versioned API blueprints and error
handlers. Nothing here contains business logic -- it only wires
together the pieces defined elsewhere in `app/`.
"""

from flask import Flask

from app.config import get_config
from app.database import db as database
from app.errors.handlers import register_error_handlers
from app.extensions import init_cors
from app.utils.logging import configure_logging, register_request_logging


def create_app(config_name: str | None = None) -> Flask:
    app = Flask(__name__)

    # 1. Configuration
    config_class = get_config(config_name)
    app.config.from_object(config_class)

    # 2. Logging (structured, request-scoped)
    configure_logging(app)
    register_request_logging(app)

    # 3. CORS
    init_cors(app)

    # 4. Database
    database.init_app(app)

    # 5. Versioned API blueprints
    from app.api.v1 import create_v1_blueprint

    app.register_blueprint(create_v1_blueprint(), url_prefix=app.config["API_PREFIX"])

    # 6. Centralized error handling (registered last so it wraps everything above)
    register_error_handlers(app)

    app.logger.info("XRisk backend started in '%s' mode", app.config["ENV"])

    return app
