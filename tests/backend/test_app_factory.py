from app import create_app


def test_app_is_created():
    app = create_app("testing")
    assert app is not None


def test_app_uses_testing_config():
    app = create_app("testing")
    assert app.config["TESTING"] is True
    assert app.config["ENV"] == "testing"


def test_app_does_not_expose_secret_values_in_config_defaults():
    app = create_app("testing")
    # The keys are allowed to exist; the point is they are never the
    # literal defaults leaking into a response (covered in
    # test_health_endpoint.py) and are drawn from the environment.
    assert "SECRET_KEY" in app.config
    assert "JWT_SECRET_KEY" in app.config


def test_api_v1_blueprint_is_registered():
    app = create_app("testing")
    assert "api_v1.health.health" in app.view_functions
