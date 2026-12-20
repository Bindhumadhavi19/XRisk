from unittest.mock import MagicMock

from pymongo.errors import ServerSelectionTimeoutError

from app.database import mongo
from app.services.health_service import HealthService


def test_health_returns_200(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200


def test_health_response_envelope(client):
    response = client.get("/api/v1/health")
    body = response.get_json()

    assert body["success"] is True
    assert "data" in body
    assert body["data"]["status"] == "ok"
    assert "version" in body["data"]
    assert "environment" in body["data"]
    assert "uptime_seconds" in body["data"]
    assert body["data"]["database"] == {"status": "up", "reachable": True}


def test_health_does_not_expose_secrets(client):
    response = client.get("/api/v1/health")
    raw_body = response.get_data(as_text=True).lower()

    forbidden_fragments = [
        "secret_key",
        "jwt_secret",
        "database_url",
        "mongo_uri",
        "change-me-in-.env",
        "sqlite:///",
        "mongodb://",
    ]
    for fragment in forbidden_fragments:
        assert fragment not in raw_body


def test_health_content_type_is_json(client):
    response = client.get("/api/v1/health")
    assert response.content_type.startswith("application/json")


def test_health_returns_503_when_mongodb_unreachable(app, client):
    failing_client = MagicMock()
    failing_client.admin.command.side_effect = ServerSelectionTimeoutError(
        "mongodb://dbuser:SuperSecret123@mongo.internal:27017 timed out"
    )
    mongo.init_app(app, client=failing_client)

    response = client.get("/api/v1/health")
    body = response.get_json()
    raw_text = response.get_data(as_text=True)

    assert response.status_code == 503
    assert body["success"] is False
    assert body["error"]["code"] == "SERVICE_UNAVAILABLE"
    assert body["error"]["details"]["status"] == "degraded"
    assert body["error"]["details"]["database"] == {
        "status": "down",
        "reachable": False,
    }
    assert "version" in body["error"]["details"]
    assert "environment" in body["error"]["details"]
    assert "uptime_seconds" in body["error"]["details"]
    assert "SuperSecret123" not in raw_text
    assert "mongodb://" not in raw_text


def test_health_service_unit_with_custom_ping_callable():
    healthy_service = HealthService(
        version="v1", environment="testing", db_ping=lambda: True
    )
    healthy_status = healthy_service.get_status()
    assert healthy_status["status"] == "ok"
    assert healthy_status["database"] == {"status": "up", "reachable": True}

    unhealthy_service = HealthService(
        version="v1", environment="testing", db_ping=lambda: False
    )
    unhealthy_status = unhealthy_service.get_status()
    assert unhealthy_status["status"] == "degraded"
    assert unhealthy_status["database"] == {"status": "down", "reachable": False}
