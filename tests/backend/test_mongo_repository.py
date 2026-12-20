from unittest.mock import MagicMock

import pytest
from bson import ObjectId
from pymongo import ReturnDocument
from pymongo.errors import ConnectionFailure, DuplicateKeyError, ServerSelectionTimeoutError

from app.database import mongo
from app.errors.exceptions import (
    ConflictAPIError,
    ServiceUnavailableAPIError,
    ValidationAPIError,
)
from app.repositories.mongo_repository import (
    MongoRepository,
    serialize_document,
    to_object_id,
)

VALID_HEX_ID = "507f1f77bcf86cd799439011"
VALID_OID = ObjectId(VALID_HEX_ID)


def test_to_object_id_valid_and_invalid_inputs():
    assert to_object_id(VALID_HEX_ID) == VALID_OID
    assert to_object_id(f"  {VALID_HEX_ID}  ") == VALID_OID
    assert to_object_id(VALID_OID) == VALID_OID

    for invalid_value in ["", "   ", "not-an-object-id", "123456789012", None, 12345]:
        with pytest.raises(ValidationAPIError) as exc_info:
            to_object_id(invalid_value)  # type: ignore[arg-type]
        assert exc_info.value.status_code == 422
        assert exc_info.value.code == "VALIDATION_ERROR"


def test_serialize_document_converts_nested_object_ids_without_mutation():
    assert serialize_document(None) is None

    nested_oid = ObjectId("507f191e810c19729de860ea")
    raw_doc = {
        "_id": VALID_OID,
        "name": "risk_model_v1",
        "meta": {"owner_id": nested_oid},
        "related_ids": [VALID_OID, nested_oid],
    }

    serialized = serialize_document(raw_doc)

    assert serialized == {
        "_id": VALID_HEX_ID,
        "name": "risk_model_v1",
        "meta": {"owner_id": str(nested_oid)},
        "related_ids": [VALID_HEX_ID, str(nested_oid)],
    }
    assert isinstance(raw_doc["_id"], ObjectId)


def test_find_by_id_returns_serialized_document_or_none():
    mock_collection = MagicMock()
    mock_collection.find_one.return_value = {"_id": VALID_OID, "status": "ready"}
    repo = MongoRepository(collection=mock_collection)

    result = repo.find_by_id(VALID_HEX_ID)
    assert result == {"_id": VALID_HEX_ID, "status": "ready"}
    mock_collection.find_one.assert_called_once_with({"_id": VALID_OID})

    mock_collection.find_one.return_value = None
    assert repo.find_by_id(VALID_HEX_ID) is None


def test_find_one_and_find_many_operations():
    mock_collection = MagicMock()
    mock_collection.find_one.return_value = {"_id": VALID_OID, "domain": "credit"}

    cursor_mock = MagicMock()
    cursor_mock.sort.return_value = cursor_mock
    cursor_mock.skip.return_value = cursor_mock
    cursor_mock.limit.return_value = cursor_mock
    cursor_mock.__iter__.return_value = iter(
        [
            {"_id": VALID_OID, "domain": "credit"},
            {"_id": ObjectId("507f191e810c19729de860ea"), "domain": "credit"},
        ]
    )
    mock_collection.find.return_value = cursor_mock

    repo = MongoRepository(collection=mock_collection)

    single = repo.find_one({"domain": "credit"})
    assert single == {"_id": VALID_HEX_ID, "domain": "credit"}

    many = repo.find_many(
        {"domain": "credit"}, limit=10, skip=5, sort=[("created_at", -1)]
    )
    assert len(many) == 2
    assert many[0]["_id"] == VALID_HEX_ID
    cursor_mock.sort.assert_called_once_with([("created_at", -1)])
    cursor_mock.skip.assert_called_once_with(5)
    cursor_mock.limit.assert_called_once_with(10)


def test_insert_one_returns_serialized_document_with_id():
    mock_collection = MagicMock()
    insert_result = MagicMock()
    insert_result.inserted_id = VALID_OID
    mock_collection.insert_one.return_value = insert_result

    repo = MongoRepository(collection=mock_collection)
    original = {"feature": "age", "importance": 0.42}

    created = repo.insert_one(original)

    assert created == {"_id": VALID_HEX_ID, "feature": "age", "importance": 0.42}
    assert "_id" not in original
    mock_collection.insert_one.assert_called_once()


def test_update_by_id_returns_updated_document_or_none_when_missing():
    mock_collection = MagicMock()
    mock_collection.find_one_and_update.return_value = {
        "_id": VALID_OID,
        "status": "completed",
    }
    repo = MongoRepository(collection=mock_collection)

    updated = repo.update_by_id(
        VALID_HEX_ID, {"_id": "ignored", "status": "completed"}
    )
    assert updated == {"_id": VALID_HEX_ID, "status": "completed"}
    mock_collection.find_one_and_update.assert_called_once_with(
        {"_id": VALID_OID},
        {"$set": {"status": "completed"}},
        return_document=ReturnDocument.AFTER,
    )

    mock_collection.find_one_and_update.return_value = None
    assert repo.update_by_id(VALID_HEX_ID, {"status": "archived"}) is None

    with pytest.raises(ValidationAPIError):
        repo.update_by_id(VALID_HEX_ID, {"_id": "only_id_field"})


def test_delete_by_id_returns_boolean_status():
    mock_collection = MagicMock()
    delete_result = MagicMock()
    delete_result.deleted_count = 1
    mock_collection.delete_one.return_value = delete_result

    repo = MongoRepository(collection=mock_collection)
    assert repo.delete_by_id(VALID_HEX_ID) is True
    mock_collection.delete_one.assert_called_once_with({"_id": VALID_OID})

    delete_result.deleted_count = 0
    assert repo.delete_by_id(VALID_HEX_ID) is False


def test_invalid_ids_raise_validation_api_error_without_querying_db():
    mock_collection = MagicMock()
    repo = MongoRepository(collection=mock_collection)

    with pytest.raises(ValidationAPIError):
        repo.find_by_id("invalid-id")

    with pytest.raises(ValidationAPIError):
        repo.update_by_id("invalid-id", {"status": "active"})

    with pytest.raises(ValidationAPIError):
        repo.delete_by_id("invalid-id")

    mock_collection.find_one.assert_not_called()
    mock_collection.find_one_and_update.assert_not_called()
    mock_collection.delete_one.assert_not_called()


def test_duplicate_key_error_maps_to_conflict_api_error():
    mock_collection = MagicMock()
    dup_err = DuplicateKeyError("E11000 duplicate key error collection: secret_uri")
    mock_collection.insert_one.side_effect = dup_err
    mock_collection.find_one_and_update.side_effect = dup_err

    repo = MongoRepository(collection=mock_collection)

    with pytest.raises(ConflictAPIError) as exc_insert:
        repo.insert_one({"email": "user@example.com"})
    assert exc_insert.value.status_code == 409
    assert "secret_uri" not in str(exc_insert.value)

    with pytest.raises(ConflictAPIError) as exc_update:
        repo.update_by_id(VALID_HEX_ID, {"email": "user@example.com"})
    assert exc_update.value.status_code == 409


def test_connection_failures_map_to_service_unavailable_without_leaking_credentials(
    app, caplog
):
    mock_collection = MagicMock()
    conn_err = ServerSelectionTimeoutError(
        "mongodb://admin:TopSecretPass@cluster.internal:27017 timed out"
    )
    mock_collection.find_one.side_effect = conn_err
    mock_collection.find.side_effect = ConnectionFailure(
        "mongodb://admin:TopSecretPass@cluster.internal:27017 reset"
    )
    mock_collection.insert_one.side_effect = conn_err
    mock_collection.find_one_and_update.side_effect = conn_err
    mock_collection.delete_one.side_effect = conn_err

    repo = MongoRepository(collection=mock_collection)

    with app.app_context():
        operations = [
            lambda: repo.find_by_id(VALID_HEX_ID),
            lambda: repo.find_one({"a": 1}),
            lambda: repo.find_many({"a": 1}),
            lambda: repo.insert_one({"a": 1}),
            lambda: repo.update_by_id(VALID_HEX_ID, {"a": 2}),
            lambda: repo.delete_by_id(VALID_HEX_ID),
        ]
        for op in operations:
            with pytest.raises(ServiceUnavailableAPIError) as exc_info:
                op()
            assert exc_info.value.status_code == 503
            assert "TopSecretPass" not in str(exc_info.value)
            assert "mongodb://" not in str(exc_info.value)

    assert "TopSecretPass" not in caplog.text
    assert "mongodb://" not in caplog.text


def test_repository_resolves_collection_from_app_context(app):
    injected_client = MagicMock()
    mongo.init_app(app, client=injected_client)

    repo = MongoRepository(collection_name="audit_logs")
    with app.app_context():
        repo.find_one({"event": "login"})
        injected_client["xrisk_test"].__getitem__.assert_called_once_with("audit_logs")
