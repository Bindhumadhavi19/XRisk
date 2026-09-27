def test_unknown_endpoint_returns_structured_404(client):
    response = client.get("/api/v1/does-not-exist")
    body = response.get_json()

    assert response.status_code == 404
    assert body["success"] is False
    assert body["error"]["code"] == "NOT_FOUND"


def test_wrong_http_method_returns_structured_405(client):
    response = client.post("/api/v1/health")
    body = response.get_json()

    assert response.status_code == 405
    assert body["success"] is False
    assert "error" in body


def test_unversioned_path_is_not_routed(client):
    response = client.get("/health")
    assert response.status_code == 404


def test_error_response_never_returns_html(client):
    # Default Flask/Werkzeug error pages are HTML; every error in this
    # API must be JSON, including ones raised outside application code.
    response = client.get("/api/v1/does-not-exist")
    assert response.content_type.startswith("application/json")
