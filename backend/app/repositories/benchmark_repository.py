"""
Benchmark run repository for MongoDB.

Manages persistence, indexing, paginated user-scoped retrieval, individual lookup,
and deletion of multi-model benchmark records in the 'benchmark_runs' collection.
Inherits from MongoRepository for consistent serialization and error translation.
"""

from datetime import datetime, timezone
import re
from typing import Any
import uuid

from pymongo import ASCENDING, DESCENDING
from pymongo.collection import Collection
from pymongo.errors import PyMongoError

from app.errors.exceptions import ServiceUnavailableAPIError, ValidationAPIError
from app.repositories.mongo_repository import MongoRepository, _log_db_error

BENCHMARK_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_\-]+$")


class BenchmarkRepository(MongoRepository):
    """Repository handling CRUD operations for benchmark_runs documents."""

    collection_name: str = "benchmark_runs"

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
        """Create indexes on benchmark_runs collection if not already ensured."""
        if self._indexes_ensured:
            return

        try:
            col = self._collection()
            if hasattr(col, "create_index") and callable(col.create_index):
                col.create_index([("benchmark_id", ASCENDING)], unique=True)
                col.create_index([("created_at", DESCENDING)])
                col.create_index([("sector", ASCENDING), ("created_at", DESCENDING)])
                col.create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
            self._indexes_ensured = True
        except PyMongoError as exc:
            _log_db_error("ensure_indexes_benchmarks", exc)

    def save_benchmark(self, document: dict[str, Any]) -> dict[str, Any]:
        """
        Persist a compact benchmark summary document to MongoDB.

        Generates a unique benchmark_id if missing and records UTC creation timestamp.
        """
        if not isinstance(document, dict) or not document:
            raise ValidationAPIError(
                "Invalid benchmark document.",
                details={"document": "Document must be a non-empty dictionary."},
            )

        self.ensure_indexes()
        doc = dict(document)

        if not doc.get("benchmark_id"):
            doc["benchmark_id"] = f"bench_{uuid.uuid4().hex[:12]}"

        if not doc.get("created_at"):
            doc["created_at"] = datetime.now(timezone.utc).isoformat()

        return self.insert_one(doc)

    def get_by_benchmark_id(
        self, benchmark_id: str, *, user_id: str | None = None
    ) -> dict[str, Any] | None:
        """Find a single benchmark record by `benchmark_id`, optionally scoped to `user_id`."""
        if not isinstance(benchmark_id, str) or not benchmark_id.strip():
            raise ValidationAPIError(
                "Invalid benchmark_id.",
                details={"benchmark_id": "Must be a non-empty string identifier."},
            )

        cleaned_id = benchmark_id.strip()
        if not BENCHMARK_ID_PATTERN.match(cleaned_id):
            raise ValidationAPIError(
                "Invalid benchmark_id format.",
                details={"benchmark_id": "Contains invalid characters."},
            )

        query: dict[str, Any] = {"benchmark_id": cleaned_id}
        if user_id is not None:
            query["user_id"] = str(user_id)

        return self.find_one(query)

    def list_benchmarks(
        self,
        *,
        page: int = 1,
        limit: int = 20,
        sector: str | None = None,
        user_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Retrieve paginated benchmark history scoped to `user_id` and optional `sector`."""
        if not isinstance(page, int) or page < 1:
            raise ValidationAPIError(
                "Invalid 'page' parameter.",
                details={"page": "Page must be an integer >= 1."},
            )

        if not isinstance(limit, int) or limit < 1 or limit > 100:
            raise ValidationAPIError(
                "Invalid 'limit' parameter.",
                details={"limit": "Limit must be an integer between 1 and 100."},
            )

        filter_query: dict[str, Any] = {}
        if user_id is not None:
            filter_query["user_id"] = str(user_id)
        if sector and isinstance(sector, str) and sector.strip():
            filter_query["sector"] = sector.strip()

        try:
            col = self._collection()
            total_count = 0
            if hasattr(col, "count_documents") and callable(col.count_documents):
                total_count = int(col.count_documents(filter_query))
        except PyMongoError as exc:
            _log_db_error("count_benchmark_documents", exc)
            raise ServiceUnavailableAPIError("Database service is unavailable") from None

        skip = (page - 1) * limit
        records = self.find_many(
            filter_query,
            limit=limit,
            skip=skip,
            sort=[("created_at", -1)],
        )
        return records, total_count

    def delete_by_benchmark_id(
        self, benchmark_id: str, *, user_id: str | None = None
    ) -> bool:
        """Delete a single benchmark record by `benchmark_id`, scoped to `user_id`."""
        if not isinstance(benchmark_id, str) or not benchmark_id.strip():
            raise ValidationAPIError(
                "Invalid benchmark_id.",
                details={"benchmark_id": "Must be a non-empty string identifier."},
            )

        cleaned_id = benchmark_id.strip()
        if not BENCHMARK_ID_PATTERN.match(cleaned_id):
            raise ValidationAPIError(
                "Invalid benchmark_id format.",
                details={"benchmark_id": "Contains invalid characters."},
            )

        query: dict[str, Any] = {"benchmark_id": cleaned_id}
        if user_id is not None:
            query["user_id"] = str(user_id)

        try:
            result = self._collection().delete_one(query)
            deleted_count = getattr(result, "deleted_count", 0)
            return bool(deleted_count and deleted_count > 0)
        except PyMongoError as exc:
            _log_db_error("delete_by_benchmark_id", exc)
            raise ServiceUnavailableAPIError("Database service is unavailable") from None
