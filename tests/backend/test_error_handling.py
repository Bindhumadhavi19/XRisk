from app.errors.exceptions import NotFoundAPIError, ValidationAPIError


def test_api_error_subclass_is_translated_to_json(app):
    @app.route("/__test_not_found__")
    def _raise_not_found():
        raise NotFoundAPIError("Widget not found", details={"widget_id": 42})

    client = app.test_client()
    response = client.get("/__test_not_found__")
    body = response.get_json()

    assert response.status_code == 404
    assert body["success"] is False
    assert body["error"]["code"] == "NOT_FOUND"
    assert body["error"]["message"] == "Widget not found"
    assert body["error"]["details"] == {"widget_id": 42}


def test_validation_api_error_returns_422(app):
    @app.route("/__test_validation__")
    def _raise_validation():
        raise ValidationAPIError("Bad input", details={"name": "This field is required."})

    client = app.test_client()
    response = client.get("/__test_validation__")
    body = response.get_json()

    assert response.status_code == 422
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["details"]["name"] == "This field is required."


def test_unexpected_exception_returns_generic_500_without_leaking_details(app):
    @app.route("/__test_crash__")
    def _raise_unexpected():
        raise RuntimeError("super secret internal detail: db password is hunter2")

    app.config["PROPAGATE_EXCEPTIONS"] = False
    app.config["DEBUG"] = False
    app.testing = False  # ensure the generic Exception handler runs, not Werkzeug's debugger
    client = app.test_client()
    response = client.get("/__test_crash__")
    body = response.get_json()

    assert response.status_code == 500
    assert body["success"] is False
    assert body["error"]["code"] == "INTERNAL_SERVER_ERROR"
    assert "hunter2" not in response.get_data(as_text=True)
    assert "db password" not in response.get_data(as_text=True)
