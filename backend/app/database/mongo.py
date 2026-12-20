"""
MongoDB connection and lifecycle management.

Maintains an application-scoped `MongoClient` stored in
`app.extensions["mongo_client"]` so connection pooling is reused across
requests rather than re-created per request. Supports dependency
injection for isolated unit testing without a live MongoDB server.
"""

from typing import Any

from flask import Flask, current_app
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import PyMongoError

from app.errors.exceptions import ServiceUnavailableAPIError

MONGO_CLIENT_EXTENSION_KEY = "mongo_client"
_MONGO_URI_CACHE_KEY = "_mongo_client_uri"
_MONGO_INJECTED_KEY = "_mongo_client_injected"


def _create_mongo_client(app: Flask) -> MongoClient:
    """Instantiate a configured MongoClient without exposing URI credentials."""
    uri = app.config.get("MONGO_URI")
    if not isinstance(uri, str) or not uri.strip():
        raise ServiceUnavailableAPIError("Database configuration is incomplete")

    connect_timeout_ms = int(app.config.get("MONGO_CONNECT_TIMEOUT_MS", 3000))
    server_selection_timeout_ms = int(
        app.config.get("MONGO_SERVER_SELECTION_TIMEOUT_MS", 3000)
    )

    client_kwargs: dict[str, Any] = {
        "connectTimeoutMS": connect_timeout_ms,
        "serverSelectionTimeoutMS": server_selection_timeout_ms,
        "connect": False,
    }
    if app.config.get("MONGO_TLS"):
        client_kwargs["tls"] = True
    ca_file = app.config.get("MONGO_TLS_CA_FILE")
    if ca_file:
        client_kwargs["tls"] = True
        client_kwargs["tlsCAFile"] = ca_file
    cert_key_file = app.config.get("MONGO_TLS_CERT_KEY_FILE")
    if cert_key_file:
        client_kwargs["tls"] = True
        client_kwargs["tlsCertificateKeyFile"] = cert_key_file

    try:
        return MongoClient(uri.strip(), **client_kwargs)
    except (PyMongoError, ValueError, TypeError) as exc:
        app.logger.error(
            "Failed to initialize MongoDB client (%s)", exc.__class__.__name__
        )
        raise ServiceUnavailableAPIError("Database service is unavailable") from None


def init_app(app: Flask, client: Any | None = None) -> None:
    """
    Initialize the app-scoped MongoDB client on `app.extensions["mongo_client"]`.

    A fake or mock client may be passed via `client` for unit testing.
    """
    if client is not None:
        app.extensions[MONGO_CLIENT_EXTENSION_KEY] = client
        app.extensions[_MONGO_INJECTED_KEY] = True
        app.extensions[_MONGO_URI_CACHE_KEY] = None
        return

    app.extensions[_MONGO_INJECTED_KEY] = False
    uri = app.config.get("MONGO_URI")
    if isinstance(uri, str) and uri.strip():
        try:
            app.extensions[MONGO_CLIENT_EXTENSION_KEY] = _create_mongo_client(app)
            app.extensions[_MONGO_URI_CACHE_KEY] = uri
        except ServiceUnavailableAPIError:
            app.extensions[MONGO_CLIENT_EXTENSION_KEY] = None
            app.extensions[_MONGO_URI_CACHE_KEY] = None
    else:
        app.extensions[MONGO_CLIENT_EXTENSION_KEY] = None
        app.extensions[_MONGO_URI_CACHE_KEY] = None


def get_client(client: Any | None = None) -> Any:
    """Return the active app-scoped MongoClient (or an explicitly injected client)."""
    if client is not None:
        return client

    existing = current_app.extensions.get(MONGO_CLIENT_EXTENSION_KEY)
    injected = current_app.extensions.get(_MONGO_INJECTED_KEY, False)

    if injected and existing is not None:
        return existing

    uri = current_app.config.get("MONGO_URI")
    if not isinstance(uri, str) or not uri.strip():
        raise ServiceUnavailableAPIError("Database configuration is incomplete")

    cached_uri = current_app.extensions.get(_MONGO_URI_CACHE_KEY)
    if existing is None or (cached_uri is not None and cached_uri != uri):
        existing = _create_mongo_client(current_app._get_current_object())
        current_app.extensions[MONGO_CLIENT_EXTENSION_KEY] = existing
        current_app.extensions[_MONGO_URI_CACHE_KEY] = uri

    return existing


def get_db(client: Any | None = None) -> Database:
    """Return the configured MongoDB database instance for the current app."""
    db_name = current_app.config.get("MONGO_DB_NAME")
    if not isinstance(db_name, str) or not db_name.strip():
        raise ServiceUnavailableAPIError("Database configuration is incomplete")

    mongo_client = get_client(client=client)
    try:
        return mongo_client[db_name.strip()]
    except PyMongoError as exc:
        current_app.logger.error(
            "MongoDB database access failed (%s)", exc.__class__.__name__
        )
        raise ServiceUnavailableAPIError("Database service is unavailable") from None


def get_collection(collection_name: str, client: Any | None = None) -> Collection:
    """Return a named MongoDB collection from the configured application database."""
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("collection_name must be a non-empty string")

    db = get_db(client=client)
    try:
        return db[collection_name.strip()]
    except PyMongoError as exc:
        current_app.logger.error(
            "MongoDB collection access failed (%s)", exc.__class__.__name__
        )
        raise ServiceUnavailableAPIError("Database service is unavailable") from None


def ping_db(client: Any | None = None, raise_on_error: bool = False) -> bool:
    """
    Verify MongoDB connectivity via `admin.command("ping")`.

    Returns True when reachable, or False on connection/configuration failure
    unless `raise_on_error=True` is specified (which raises
    `ServiceUnavailableAPIError`). Credentials and URIs are never logged or
    included in exceptions.
    """
    try:
        mongo_client = get_client(client=client)
        result = mongo_client.admin.command("ping")
        is_healthy = bool(isinstance(result, dict) and result.get("ok"))
        if not is_healthy and raise_on_error:
            raise ServiceUnavailableAPIError("Database service is unavailable")
        return is_healthy
    except ServiceUnavailableAPIError as exc:
        current_app.logger.warning(
            "MongoDB ping failed (%s)", exc.__class__.__name__
        )
        if raise_on_error:
            raise
        return False
    except PyMongoError as exc:
        current_app.logger.warning(
            "MongoDB ping failed (%s)", exc.__class__.__name__
        )
        if raise_on_error:
            raise ServiceUnavailableAPIError(
                "Database service is unavailable"
            ) from None
        return False


def close_client(app: Flask | None = None) -> None:
    """Close and remove the stored app-scoped MongoClient if present."""
    target_app = app or current_app._get_current_object()
    client = target_app.extensions.pop(MONGO_CLIENT_EXTENSION_KEY, None)
    target_app.extensions.pop(_MONGO_URI_CACHE_KEY, None)
    target_app.extensions.pop(_MONGO_INJECTED_KEY, None)
    if client is not None and hasattr(client, "close"):
        client.close()
