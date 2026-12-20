"""
Reusable MongoDB repository layer.

Provides common document CRUD helpers, BSON `ObjectId` validation and
serialization, and consistent translation of PyMongo exceptions into the
application's `APIError` hierarchy without leaking connection strings or
credentials.

Return value conventions:
- `find_by_id(document_id)` -> serialized `dict` if found, else `None`
- `find_one(filter_query)` -> serialized `dict` if found, else `None`
- `find_many(filter_query, ...)` -> `list[dict]` of serialized documents (`[]` if none)
- `insert_one(document)` -> serialized `dict` including string `"_id"`
- `update_by_id(document_id, update_fields)` -> updated serialized `dict` if found, else `None`
- `delete_by_id(document_id)` -> `True` if a document was deleted, `False` if not found
"""

from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from flask import current_app, has_app_context
from pymongo import ReturnDocument
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError, PyMongoError

from app.database.mongo import get_collection
from app.errors.exceptions import (
    ConflictAPIError,
    ServiceUnavailableAPIError,
    ValidationAPIError,
)


def to_object_id(value: str | ObjectId, field_name: str = "id") -> ObjectId:
    """
    Validate and convert a string or `ObjectId` into a `bson.ObjectId`.

    Raises `ValidationAPIError` (HTTP 422) if `value` is not a valid
    24-character hexadecimal ObjectId string or `ObjectId` instance.
    """
    if isinstance(value, ObjectId):
        return value

    if not isinstance(value, str) or not value.strip():
        raise ValidationAPIError(
            f"Invalid {field_name}.",
            details={field_name: "Must be a valid 24-character hex ObjectId."},
        )

    cleaned = value.strip()
    try:
        return ObjectId(cleaned)
    except (InvalidId, TypeError, ValueError):
        raise ValidationAPIError(
            f"Invalid {field_name}.",
            details={field_name: "Must be a valid 24-character hex ObjectId."},
        ) from None


def _serialize_value(value: Any) -> Any:
    """Recursively convert BSON `ObjectId` instances into plain strings."""
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, dict):
        return {k: _serialize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    return value


def serialize_document(document: dict[str, Any] | None) -> dict[str, Any] | None:
    """
    Return a JSON-safe shallow/deep copy of a MongoDB document with all
    `ObjectId` values (including `_id`) converted to strings.
    """
    if document is None:
        return None
    return {key: _serialize_value(val) for key, val in document.items()}


def _log_db_error(operation: str, exc: Exception) -> None:
    """Log the failed operation and exception class name without exposing secrets."""
    if has_app_context():
        current_app.logger.error(
            "MongoDB %s failed (%s)", operation, exc.__class__.__name__
        )


class MongoRepository:
    """
    Base repository for MongoDB collections.

    Subclasses may set `collection_name = "..."` or pass `collection` /
    `collection_name` to `__init__`. Tests can inject a mock collection
    directly via `MongoRepository(collection=mock_collection)`.
    """

    collection_name: str = ""

    def __init__(
        self,
        collection: Collection | Any | None = None,
        collection_name: str | None = None,
    ) -> None:
        self._injected_collection = collection
        if collection_name is not None:
            self.collection_name = collection_name

    def _collection(self) -> Collection | Any:
        if self._injected_collection is not None:
            return self._injected_collection

        if not isinstance(self.collection_name, str) or not self.collection_name.strip():
            raise ValueError(
                "MongoRepository requires a non-empty 'collection_name' or an injected collection."
            )

        return get_collection(self.collection_name.strip())

    def find_by_id(self, document_id: str | ObjectId) -> dict[str, Any] | None:
        """Find a single document by its `_id`. Returns serialized dict or `None`."""
        oid = to_object_id(document_id)
        try:
            doc = self._collection().find_one({"_id": oid})
            return serialize_document(doc)
        except PyMongoError as exc:
            _log_db_error("find_by_id", exc)
            raise ServiceUnavailableAPIError("Database service is unavailable") from None

    def find_one(
        self, filter_query: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """Find the first document matching `filter_query`. Returns serialized dict or `None`."""
        if filter_query is not None and not isinstance(filter_query, dict):
            raise ValidationAPIError(
                "Invalid filter query.",
                details={"filter": "Filter query must be a dictionary."},
            )
        try:
            doc = self._collection().find_one(filter_query or {})
            return serialize_document(doc)
        except PyMongoError as exc:
            _log_db_error("find_one", exc)
            raise ServiceUnavailableAPIError("Database service is unavailable") from None

    def find_many(
        self,
        filter_query: dict[str, Any] | None = None,
        *,
        limit: int | None = None,
        skip: int = 0,
        sort: list[tuple[str, int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Find all documents matching `filter_query`. Returns a list of serialized dicts."""
        if filter_query is not None and not isinstance(filter_query, dict):
            raise ValidationAPIError(
                "Invalid filter query.",
                details={"filter": "Filter query must be a dictionary."},
            )
        try:
            cursor = self._collection().find(filter_query or {})
            if sort:
                cursor = cursor.sort(sort)
            if skip > 0:
                cursor = cursor.skip(skip)
            if limit is not None:
                cursor = cursor.limit(limit)
            return [serialize_document(doc) for doc in cursor if doc is not None]
        except PyMongoError as exc:
            _log_db_error("find_many", exc)
            raise ServiceUnavailableAPIError("Database service is unavailable") from None

    def insert_one(self, document: dict[str, Any]) -> dict[str, Any]:
        """
        Insert a single document and return the serialized document with string `_id`.

        Maps `DuplicateKeyError` to `ConflictAPIError` (HTTP 409).
        """
        if not isinstance(document, dict) or not document:
            raise ValidationAPIError(
                "Invalid document payload.",
                details={"document": "Document must be a non-empty dictionary."},
            )

        payload = dict(document)
        try:
            result = self._collection().insert_one(payload)
            if result is not None and getattr(result, "inserted_id", None) is not None:
                payload["_id"] = result.inserted_id
            return serialize_document(payload) or {}
        except DuplicateKeyError as exc:
            _log_db_error("insert_one", exc)
            raise ConflictAPIError("Resource already exists.") from None
        except PyMongoError as exc:
            _log_db_error("insert_one", exc)
            raise ServiceUnavailableAPIError("Database service is unavailable") from None

    def update_by_id(
        self, document_id: str | ObjectId, update_fields: dict[str, Any]
    ) -> dict[str, Any] | None:
        """
        Update fields on a document by `_id` using `$set`.

        Returns the updated serialized document dict, or `None` if no document
        matched `document_id`. Maps `DuplicateKeyError` to `ConflictAPIError`.
        """
        oid = to_object_id(document_id)
        if not isinstance(update_fields, dict):
            raise ValidationAPIError(
                "Invalid update payload.",
                details={"update": "Update payload must be a non-empty dictionary."},
            )

        clean_fields = {k: v for k, v in update_fields.items() if k != "_id"}
        if not clean_fields:
            raise ValidationAPIError(
                "Invalid update payload.",
                details={"update": "Update payload must contain at least one updatable field."},
            )

        try:
            updated = self._collection().find_one_and_update(
                {"_id": oid},
                {"$set": clean_fields},
                return_document=ReturnDocument.AFTER,
            )
            return serialize_document(updated)
        except DuplicateKeyError as exc:
            _log_db_error("update_by_id", exc)
            raise ConflictAPIError("Resource conflict with existing record.") from None
        except PyMongoError as exc:
            _log_db_error("update_by_id", exc)
            raise ServiceUnavailableAPIError("Database service is unavailable") from None

    def delete_by_id(self, document_id: str | ObjectId) -> bool:
        """
        Delete a single document by `_id`.

        Returns `True` if a document was deleted, or `False` if no document
        matched `document_id`.
        """
        oid = to_object_id(document_id)
        try:
            result = self._collection().delete_one({"_id": oid})
            deleted_count = getattr(result, "deleted_count", 0)
            return bool(deleted_count and deleted_count > 0)
        except PyMongoError as exc:
            _log_db_error("delete_by_id", exc)
            raise ServiceUnavailableAPIError("Database service is unavailable") from None
