"""
Windows & cross-platform production WSGI entry point powered by Waitress.

Usage:
    set FLASK_ENV=production
    python backend/run_prod.py
"""

import os

from dotenv import load_dotenv
from waitress import serve

load_dotenv()

from app import create_app  # noqa: E402

app = create_app("production")

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", os.environ.get("FLASK_PORT", "5000")))
    threads = int(os.environ.get("WAITRESS_THREADS", "4"))
    connection_limit = int(os.environ.get("WAITRESS_CONNECTION_LIMIT", "100"))
    app.logger.info(
        "Starting XRisk production Waitress server on %s:%s (threads=%s)",
        host,
        port,
        threads,
    )
    serve(
        app,
        host=host,
        port=port,
        threads=threads,
        connection_limit=connection_limit,
        ident=None,
    )
