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


def test_health_does_not_expose_secrets(client):
    response = client.get("/api/v1/health")
    raw_body = response.get_data(as_text=True).lower()

    forbidden_fragments = [
        "secret_key",
        "jwt_secret",
        "database_url",
        "change-me-in-.env",
        "sqlite:///",
    ]
    for fragment in forbidden_fragments:
        assert fragment not in raw_body


def test_health_content_type_is_json(client):
    response = client.get("/api/v1/health")
    assert response.content_type.startswith("application/json")
