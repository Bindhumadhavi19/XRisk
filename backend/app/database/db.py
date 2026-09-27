"""
Database connection layer.

Kept deliberately minimal for this foundation: no models exist yet, so
this wraps stdlib `sqlite3` behind a small interface that repositories
depend on. Swapping this for Flask-SQLAlchemy (or another ORM) later
only requires changing this file and BaseRepository -- routes,
controllers and services never talk to the database directly.
"""

import sqlite3
from contextlib import contextmanager

from flask import current_app, g


def _connect(database_url: str) -> sqlite3.Connection:
    # This foundation only supports the "sqlite:///<path>" form.
    # A real deployment would parse DATABASE_URL and dispatch to the
    # appropriate driver/ORM here.
    path = database_url.replace("sqlite:///", "", 1) if database_url.startswith("sqlite:///") else database_url
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def get_db() -> sqlite3.Connection:
    """Return a request-scoped database connection, creating it if needed."""
    if "db_conn" not in g:
        g.db_conn = _connect(current_app.config["DATABASE_URL"])
    return g.db_conn


def close_db(_exception=None) -> None:
    conn = g.pop("db_conn", None)
    if conn is not None:
        conn.close()


def init_app(app) -> None:
    app.teardown_appcontext(close_db)


@contextmanager
def db_session():
    """Context manager for scripts/tests that need a connection outside a request."""
    conn = None
    try:
        from flask import has_app_context

        if has_app_context():
            conn = get_db()
            yield conn
        else:
            raise RuntimeError("db_session() requires an active Flask application context")
    finally:
        pass
