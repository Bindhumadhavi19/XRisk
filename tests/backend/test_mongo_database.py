from unittest.mock import MagicMock, patch

import pytest
from pymongo.errors import ConnectionFailure, ConfigurationError, ServerSelectionTimeoutError

from app import create_app
from app.database import mongo
from app.errors.exceptions import ServiceUnavailableAPIError


def test_mongo_config_defaults_and_sensitive_keys(app):
    assert "MONGO_URI" in app.config
    assert "MONGO_DB_NAME" in app.config
    assert app.config["MONGO_DB_NAME"] == "xrisk_test"
    assert isinstance(app.config["MONGO_CONNECT_TIMEOUT_MS"], int)
    assert isinstance(app.config["MONGO_SERVER_SELECTION_TIMEOUT_MS"], int)
    assert "MONGO_URI" in app.config["SENSITIVE_KEYS"]


def test_create_app_registers_mongo_client_extension():
    with patch("app.database.mongo.MongoClient") as mock_client_cls:
        fake_instance = MagicMock()
        mock_client_cls.return_value = fake_instance

        app = create_app("testing")

        assert "mongo_client" in app.extensions
        assert app.extensions["mongo_client"] is fake_instance
        mock_client_cls.assert_called_once_with(
            app.config["MONGO_URI"],
            connectTimeoutMS=app.config["MONGO_CONNECT_TIMEOUT_MS"],
            serverSelectionTimeoutMS=app.config["MONGO_SERVER_SELECTION_TIMEOUT_MS"],
            connect=False,
        )


def test_init_app_supports_dependency_injection(app):
    injected_client = MagicMock()
    mongo.init_app(app, client=injected_client)

    with app.app_context():
        assert mongo.get_client() is injected_client
        db = mongo.get_db()
        injected_client.__getitem__.assert_called_once_with("xrisk_test")
        assert db is injected_client.__getitem__.return_value


def test_get_collection_returns_named_collection_and_validates_name(app):
    injected_client = MagicMock()
    mongo.init_app(app, client=injected_client)

    with app.app_context():
        collection = mongo.get_collection("predictions")
        assert collection is injected_client["xrisk_test"]["predictions"]

        with pytest.raises(ValueError):
            mongo.get_collection("")

        with pytest.raises(ValueError):
            mongo.get_collection("   ")


def test_get_db_raises_service_unavailable_when_config_incomplete(app):
    with app.app_context():
        app.config["MONGO_DB_NAME"] = "   "
        with pytest.raises(ServiceUnavailableAPIError) as exc_info:
            mongo.get_db()
        assert exc_info.value.status_code == 503

    with app.app_context():
        app.config["MONGO_DB_NAME"] = "xrisk_test"
        app.config["MONGO_URI"] = ""
        app.extensions["mongo_client"] = None
        with pytest.raises(ServiceUnavailableAPIError) as exc_info:
            mongo.get_db()
        assert exc_info.value.status_code == 503


def test_ping_db_returns_true_when_admin_ping_succeeds(app):
    injected_client = MagicMock()
    injected_client.admin.command.return_value = {"ok": 1.0}
    mongo.init_app(app, client=injected_client)

    with app.app_context():
        assert mongo.ping_db() is True
        injected_client.admin.command.assert_called_once_with("ping")


def test_ping_db_handles_connection_failure_gracefully(app):
    injected_client = MagicMock()
    injected_client.admin.command.side_effect = ServerSelectionTimeoutError(
        "mongodb://admin:topsecret123@db.internal:27017 timed out"
    )
    mongo.init_app(app, client=injected_client)

    with app.app_context():
        assert mongo.ping_db() is False

        with pytest.raises(ServiceUnavailableAPIError) as exc_info:
            mongo.ping_db(raise_on_error=True)

        assert exc_info.value.status_code == 503
        assert "topsecret123" not in str(exc_info.value)
        assert "mongodb://" not in str(exc_info.value)


def test_mongo_errors_never_expose_credentials_in_api_response_or_logs(app, caplog):
    secret_uri = "mongodb://dbadmin:MySuperSecretPass99@cluster.internal:27017/xrisk"
    app.config["MONGO_URI"] = secret_uri

    with patch(
        "app.database.mongo.MongoClient",
        side_effect=ConfigurationError(f"Invalid URI: {secret_uri}"),
    ):
        mongo.init_app(app)

        @app.route("/__test_mongo_unavailable__")
        def _trigger_mongo():
            mongo.get_db()
            return {"ok": True}

        client = app.test_client()
        response = client.get("/__test_mongo_unavailable__")
        body = response.get_json()
        raw_text = response.get_data(as_text=True)

        assert response.status_code == 503
        assert body["success"] is False
        assert body["error"]["code"] == "SERVICE_UNAVAILABLE"
        assert "MySuperSecretPass99" not in raw_text
        assert "dbadmin" not in raw_text
        assert "mongodb://" not in raw_text
        assert "MySuperSecretPass99" not in caplog.text
        assert "mongodb://" not in caplog.text


def test_close_client_closes_and_clears_extension(app):
    injected_client = MagicMock()
    mongo.init_app(app, client=injected_client)

    mongo.close_client(app)

    injected_client.close.assert_called_once_with()
    assert app.extensions.get("mongo_client") is None
