from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
import pytest
from pymongo.errors import ConnectionFailure, DuplicateKeyError

from app.errors.exceptions import (
    ConflictAPIError,
    NotFoundAPIError,
    ServiceUnavailableAPIError,
    ValidationAPIError,
)
from app.repositories.prediction_repository import PredictionRepository
from app.services.prediction_service import PredictionService


def test_repository_save_and_retrieve_prediction():
    mock_col = MagicMock()
    repo = PredictionRepository(collection=mock_col)

    doc = {
        "sector": "Healthcare",
        "dataset_info": {"dataset_name": "Readmission"},
        "primary_prediction": {"risk_assessment": {"category": "HIGH RISK"}},
    }

    inserted_mock = MagicMock()
    inserted_mock.inserted_id = "507f1f77bcf86cd799439011"
    mock_col.insert_one.return_value = inserted_mock

    saved = repo.save_prediction(doc)

    assert saved["_id"] == "507f1f77bcf86cd799439011"
    assert "prediction_id" in saved
    assert saved["prediction_id"].startswith("pred_")
    assert "created_at" in saved
    assert mock_col.insert_one.called


def test_repository_get_by_prediction_id():
    mock_col = MagicMock()
    repo = PredictionRepository(collection=mock_col)

    mock_col.find_one.return_value = {
        "_id": "507f1f77bcf86cd799439011",
        "prediction_id": "pred_test123",
        "sector": "Finance & Banking",
    }

    found = repo.get_by_prediction_id("pred_test123")
    assert found is not None
    assert found["prediction_id"] == "pred_test123"
    assert found["sector"] == "Finance & Banking"
    mock_col.find_one.assert_called_with({"prediction_id": "pred_test123"})

    # Invalid ID formats
    with pytest.raises(ValidationAPIError):
        repo.get_by_prediction_id("")
    with pytest.raises(ValidationAPIError):
        repo.get_by_prediction_id("invalid id with spaces!")


def test_repository_list_and_pagination():
    mock_col = MagicMock()
    repo = PredictionRepository(collection=mock_col)

    mock_col.count_documents.return_value = 45
    mock_cursor = MagicMock()
    mock_cursor.sort.return_value = mock_cursor
    mock_cursor.skip.return_value = mock_cursor
    mock_cursor.limit.return_value = [
        {"_id": "1", "prediction_id": "pred_1", "sector": "Healthcare"},
        {"_id": "2", "prediction_id": "pred_2", "sector": "Healthcare"},
    ]
    mock_col.find.return_value = mock_cursor

    records, total = repo.list_predictions(page=2, limit=10, sector="Healthcare")

    assert total == 45
    assert len(records) == 2
    mock_col.count_documents.assert_called_with({"sector": "Healthcare"})
    mock_cursor.skip.assert_called_with(10)
    mock_cursor.limit.assert_called_with(10)

    # Invalid page / limit validation
    with pytest.raises(ValidationAPIError):
        repo.list_predictions(page=0)
    with pytest.raises(ValidationAPIError):
        repo.list_predictions(limit=101)


def test_repository_delete_and_clear():
    mock_col = MagicMock()
    repo = PredictionRepository(collection=mock_col)

    del_res = MagicMock()
    del_res.deleted_count = 1
    mock_col.delete_one.return_value = del_res

    assert repo.delete_by_prediction_id("pred_abc123") is True
    mock_col.delete_one.assert_called_with({"prediction_id": "pred_abc123"})

    # Not found delete
    del_res_zero = MagicMock()
    del_res_zero.deleted_count = 0
    mock_col.delete_one.return_value = del_res_zero
    assert repo.delete_by_prediction_id("pred_missing") is False

    # Clear history
    del_many_res = MagicMock()
    del_many_res.deleted_count = 15
    mock_col.delete_many.return_value = del_many_res
    cleared = repo.clear_history(sector="Education")
    assert cleared == 15
    mock_col.delete_many.assert_called_with({"sector": "Education"})


def test_repository_duplicate_key_and_connection_error():
    mock_col = MagicMock()
    repo = PredictionRepository(collection=mock_col)

    mock_col.insert_one.side_effect = DuplicateKeyError("E11000 duplicate key")
    with pytest.raises(ConflictAPIError):
        repo.save_prediction({"prediction_id": "pred_duplicate"})

    mock_col.find_one.side_effect = ConnectionFailure("MongoDB connection lost")
    with pytest.raises(ServiceUnavailableAPIError):
        repo.get_by_prediction_id("pred_abc")


def test_prediction_run_persists_safely_and_resilient_to_outages():
    mock_repo = MagicMock()
    mock_repo.save_prediction.return_value = {"prediction_id": "pred_test_saved"}

    service = PredictionService(repository=mock_repo)

    result = service.run_prediction(
        dataset_id="healthcare_clinical_risk",
        target_column="readmission_risk",
    )

    assert "prediction_id" in result
    assert result["persisted"] is True
    assert mock_repo.save_prediction.called
    saved_doc = mock_repo.save_prediction.call_args[0][0]
    assert saved_doc["prediction_id"] == result["prediction_id"]
    assert saved_doc["sector"] == "Healthcare"
    assert "holdout_evaluation" in saved_doc
    assert "primary_prediction" in saved_doc
    assert "feature_importances" in saved_doc

    # When MongoDB throws connection error, prediction still succeeds with persisted=False
    mock_repo.save_prediction.side_effect = ConnectionFailure("DB went down")
    res_outage = service.run_prediction(
        dataset_id="healthcare_clinical_risk",
        target_column="readmission_risk",
    )
    assert res_outage["task_type"] == "classification"
    assert "metrics" in res_outage
    assert res_outage["persisted"] is False


def test_history_api_get_list(auth_client):
    with patch("app.services.prediction_service.PredictionRepository") as MockRepoClass:
        mock_repo = MockRepoClass.return_value
        mock_repo.list_predictions.return_value = (
            [
                {
                    "prediction_id": "pred_1",
                    "sector": "Healthcare",
                    "created_at": "2026-11-29T14:00:00Z",
                    "model_info": {"name": "Logistic Regression"},
                    "primary_prediction": {"risk_assessment": {"category": "HIGH RISK"}},
                }
            ],
            1,
        )

        resp = auth_client.get("/api/v1/predictions/history?page=1&limit=10&sector=Healthcare")
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["success"] is True
        assert len(body["data"]) == 1
        assert body["data"][0]["prediction_id"] == "pred_1"
        assert body["meta"]["page"] == 1
        assert body["meta"]["total"] == 1

        # Invalid pagination validation
        resp_invalid = auth_client.get("/api/v1/predictions/history?page=0")
        assert resp_invalid.status_code == 422

        resp_limit = auth_client.get("/api/v1/predictions/history?limit=500")
        assert resp_limit.status_code == 422


def test_history_api_get_single_record_and_not_found(auth_client):
    with patch("app.services.prediction_service.PredictionRepository") as MockRepoClass:
        mock_repo = MockRepoClass.return_value
        mock_repo.get_by_prediction_id.return_value = {
            "prediction_id": "pred_abc123",
            "sector": "Finance & Banking",
            "primary_prediction": {"risk_assessment": {"category": "LOW RISK"}},
        }

        resp = auth_client.get("/api/v1/predictions/history/pred_abc123")
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["data"]["prediction_id"] == "pred_abc123"

        # Not found
        mock_repo.get_by_prediction_id.return_value = None
        resp_404 = auth_client.get("/api/v1/predictions/history/pred_nonexistent")
        assert resp_404.status_code == 404
        assert resp_404.get_json()["error"]["code"] == "NOT_FOUND"


def test_history_api_delete_single_record(auth_client):
    with patch("app.services.prediction_service.PredictionRepository") as MockRepoClass:
        mock_repo = MockRepoClass.return_value
        mock_repo.delete_by_prediction_id.return_value = True

        resp = auth_client.delete("/api/v1/predictions/history/pred_del123")
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["data"]["deleted"] is True
        assert body["data"]["prediction_id"] == "pred_del123"

        # Delete non-existent
        mock_repo.delete_by_prediction_id.return_value = False
        resp_404 = auth_client.delete("/api/v1/predictions/history/pred_missing")
        assert resp_404.status_code == 404


def test_history_api_clear_history(auth_client):
    with patch("app.services.prediction_service.PredictionRepository") as MockRepoClass:
        mock_repo = MockRepoClass.return_value
        mock_repo.clear_history.return_value = 8

        resp = auth_client.delete("/api/v1/predictions/history?sector=Cybersecurity")
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["data"]["deleted_count"] == 8
