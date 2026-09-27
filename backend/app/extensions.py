"""
Extension registration.

Houses cross-cutting setup that isn't a single concern of its own
(CORS here). Kept dependency-free (no flask-cors) via a small
after_request hook driven entirely by config, so behavior is
identical whether or not flask-cors is installed in a given
environment. If flask-cors is added to requirements.txt later, this
function is the only place that needs to change.
"""

from flask import request


def init_cors(app) -> None:
    origins = app.config.get("CORS_ORIGINS", ["*"])
    supports_credentials = app.config.get("CORS_SUPPORTS_CREDENTIALS", False)

    def _origin_allowed(origin: str) -> bool:
        return "*" in origins or origin in origins

    @app.after_request
    def _apply_cors_headers(response):
        origin = request.headers.get("Origin")
        if origin and _origin_allowed(origin):
            response.headers["Access-Control-Allow-Origin"] = "*" if "*" in origins else origin
            response.headers["Vary"] = "Origin"
            if supports_credentials and "*" not in origins:
                response.headers["Access-Control-Allow-Credentials"] = "true"
        return response

    @app.before_request
    def _handle_preflight():
        if request.method == "OPTIONS":
            origin = request.headers.get("Origin")
            response = app.make_default_options_response()
            if origin and _origin_allowed(origin):
                response.headers["Access-Control-Allow-Origin"] = "*" if "*" in origins else origin
                response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
                response.headers["Access-Control-Allow-Headers"] = (
                    request.headers.get("Access-Control-Request-Headers", "Content-Type, Authorization")
                )
            return response
