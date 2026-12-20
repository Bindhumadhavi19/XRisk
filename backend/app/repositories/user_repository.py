"""
User repository for MongoDB persistence.

Manages user accounts in the 'users' collection with unique indexes on
normalized lowercase email and `user_id`. Password hashes are stored securely
and stripped by `to_public_user` before returning user profiles to API callers.
"""

from datetime import datetime, timezone
from typing import Any
import uuid

from pymongo import ASCENDING
from pymongo.collection import Collection
from pymongo.errors import PyMongoError

from app.errors.exceptions import ConflictAPIError, ValidationAPIError
from app.repositories.mongo_repository import MongoRepository, _log_db_error


def to_public_user(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a sanitized user profile dictionary without credentials or internal `_id`."""
    if not doc:
        return None
    return {
        "user_id": doc.get("user_id", ""),
        "email": doc.get("email", ""),
        "name": doc.get("name", ""),
        "role": doc.get("role", "analyst"),
        "is_active": bool(doc.get("is_active", True)),
        "created_at": doc.get("created_at"),
    }


class UserRepository(MongoRepository):
    """Repository handling CRUD operations for user accounts in MongoDB."""

    collection_name: str = "users"

    def __init__(
        self,
        collection: Collection | Any | None = None,
        collection_name: str | None = None,
    ) -> None:
        super().__init__(
            collection=collection,
            collection_name=collection_name or self.collection_name,
        )
        self._indexes_ensured = False

    def ensure_indexes(self) -> None:
        """Ensure unique email and user_id indexes on the users collection."""
        if self._indexes_ensured:
            return
        try:
            col = self._collection()
            if hasattr(col, "create_index") and callable(col.create_index):
                col.create_index([("email", ASCENDING)], unique=True)
                col.create_index([("user_id", ASCENDING)], unique=True)
            self._indexes_ensured = True
        except PyMongoError as exc:
            _log_db_error("ensure_indexes_users", exc)

    def find_by_email(self, email: str) -> dict[str, Any] | None:
        """Lookup user document by normalized lowercase email (includes password_hash for verification)."""
        if not isinstance(email, str) or not email.strip():
            return None
        normalized = email.strip().lower()
        return self.find_one({"email": normalized})

    def find_by_user_id(self, user_id: str) -> dict[str, Any] | None:
        """Lookup user document by `user_id`."""
        if not isinstance(user_id, str) or not user_id.strip():
            return None
        return self.find_one({"user_id": user_id.strip()})

    def create_user(
        self,
        *,
        email: str,
        name: str,
        password_hash: str,
        role: str = "analyst",
    ) -> dict[str, Any]:
        """Persist a new user account and return sanitized public user metadata."""
        if not isinstance(email, str) or not email.strip():
            raise ValidationAPIError(
                "Valid email is required.",
                details={"email": "Provide a valid email address."},
            )
        if not isinstance(password_hash, str) or not password_hash:
            raise ValidationAPIError("Password hash is required.")

        normalized_email = email.strip().lower()
        self.ensure_indexes()

        # Check uniqueness explicitly in addition to DB unique index
        existing = self.find_by_email(normalized_email)
        if existing is not None:
            raise ConflictAPIError("An account with this email already exists.")

        doc = {
            "user_id": f"usr_{uuid.uuid4().hex[:12]}",
            "email": normalized_email,
            "name": name.strip(),
            "password_hash": password_hash,
            "role": role,
            "is_active": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        inserted = self.insert_one(doc)
        return to_public_user(inserted) or {}
