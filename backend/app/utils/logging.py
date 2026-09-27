"""
Structured logging setup.

Provides a JSON log formatter (for production / log aggregation) and a
plain formatter (for local development) and a request-scoped logger
that automatically attaches request id, method, path and status.
"""

import json
import logging
import sys
import time
import uuid
from flask import g, request


class JSONFormatter(logging.Formatter):
    """Renders each log record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Attach request context when available.
        request_id = getattr(record, "request_id", None)
        if request_id:
            payload["request_id"] = request_id
        for field in ("method", "path", "status_code", "duration_ms"):
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


class RequestContextFilter(logging.Filter):
    """Injects request_id/method/path into every log record, when in a request context."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.request_id = getattr(g, "request_id", None)
            record.method = request.method
            record.path = request.path
        except RuntimeError:
            # Outside of an application/request context (e.g. startup logs).
            pass
        return True


def configure_logging(app) -> None:
    """Attach a configured handler/formatter stack to the Flask app logger."""

    log_level = getattr(logging, app.config.get("LOG_LEVEL", "INFO").upper(), logging.INFO)

    handler = logging.StreamHandler(stream=sys.stdout)
    if app.config.get("LOG_FORMAT", "json") == "json":
        handler.setFormatter(JSONFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "[%(asctime)s] %(levelname)s in %(name)s: %(message)s"
            )
        )
    handler.addFilter(RequestContextFilter())

    app.logger.handlers = [handler]
    app.logger.setLevel(log_level)
    app.logger.propagate = False

    # Also route werkzeug's own logger through the same handler for consistency.
    werkzeug_logger = logging.getLogger("werkzeug")
    werkzeug_logger.handlers = [handler]
    werkzeug_logger.setLevel(log_level)


def register_request_logging(app) -> None:
    """Log every request's start/end with timing and a correlation id."""

    @app.before_request
    def _start_timer():
        g.request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        g.start_time = time.monotonic()

    @app.after_request
    def _log_request(response):
        duration_ms = None
        if hasattr(g, "start_time"):
            duration_ms = round((time.monotonic() - g.start_time) * 1000, 2)

        app.logger.info(
            "request completed",
            extra={"status_code": response.status_code, "duration_ms": duration_ms},
        )
        response.headers["X-Request-ID"] = getattr(g, "request_id", "")
        return response
