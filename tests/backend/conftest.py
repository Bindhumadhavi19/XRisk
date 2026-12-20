from copy import deepcopy
from unittest.mock import MagicMock

from bson import ObjectId
from pymongo.errors import DuplicateKeyError
import pytest

from app import create_app
from app.database import mongo


class _InMemoryCursor:
    def __init__(self, docs: list[dict]):
        self._docs = list(docs)

    def sort(self, sort_spec):
        for field, direction in reversed(sort_spec):
            self._docs.sort(
                key=lambda d: (d.get(field) is not None, str(d.get(field, ""))),
                reverse=(direction == -1),
            )
        return self

    def skip(self, n: int):
        self._docs = self._docs[n:]
        return self

    def limit(self, n: int):
        self._docs = self._docs[:n]
        return self

    def __iter__(self):
        return iter(deepcopy(self._docs))


class _InMemoryCollection:
    def __init__(self):
        self._docs: list[dict] = []
        self._unique_fields: list[tuple[str, ...]] = []

    def create_index(self, keys, unique: bool = False):
        if unique:
            key_tuple = tuple(k[0] for k in keys)
            if key_tuple not in self._unique_fields:
                self._unique_fields.append(key_tuple)

    @staticmethod
    def _matches(doc: dict, filt: dict | None) -> bool:
        if not filt:
            return True
        for k, v in filt.items():
            if doc.get(k) != v:
                return False
        return True

    def find_one(self, filter_query: dict | None = None):
        for d in self._docs:
            if self._matches(d, filter_query):
                return deepcopy(d)
        return None

    def find(self, filter_query: dict | None = None):
        matched = [d for d in self._docs if self._matches(d, filter_query)]
        return _InMemoryCursor(matched)

    def count_documents(self, filter_query: dict | None = None) -> int:
        return sum(1 for d in self._docs if self._matches(d, filter_query))

    def insert_one(self, document: dict):
        doc = deepcopy(document)
        if "_id" not in doc:
            doc["_id"] = ObjectId()
        for uniq_tuple in self._unique_fields:
            for existing in self._docs:
                if all(existing.get(k) == doc.get(k) and doc.get(k) is not None for k in uniq_tuple):
                    raise DuplicateKeyError(f"Duplicate key on {uniq_tuple}")
        self._docs.append(doc)
        res = MagicMock()
        res.inserted_id = doc["_id"]
        return res

    def update_one(self, filter_query: dict, update: dict, upsert: bool = False):
        for idx, doc in enumerate(self._docs):
            if self._matches(doc, filter_query):
                if "$set" in update:
                    self._docs[idx].update(deepcopy(update["$set"]))
                res = MagicMock()
                res.matched_count = 1
                res.modified_count = 1
                return res
        if upsert:
            new_doc = dict(filter_query)
            if "$set" in update:
                new_doc.update(deepcopy(update["$set"]))
            self.insert_one(new_doc)
        res = MagicMock()
        res.matched_count = 0
        res.modified_count = 0
        return res

    def delete_one(self, filter_query: dict):
        res = MagicMock()
        for idx, doc in enumerate(self._docs):
            if self._matches(doc, filter_query):
                self._docs.pop(idx)
                res.deleted_count = 1
                return res
        res.deleted_count = 0
        return res

    def delete_many(self, filter_query: dict):
        before = len(self._docs)
        self._docs = [d for d in self._docs if not self._matches(d, filter_query)]
        res = MagicMock()
        res.deleted_count = before - len(self._docs)
        return res


class _InMemoryDatabase:
    def __init__(self):
        self._collections: dict[str, _InMemoryCollection] = {}

    def __getitem__(self, name: str) -> _InMemoryCollection:
        if name not in self._collections:
            self._collections[name] = _InMemoryCollection()
        return self._collections[name]


class InMemoryMongoClient:
    """Thread/test-safe in-memory MongoClient drop-in supporting CRUD & unique indexes."""

    def __init__(self):
        self._dbs: dict[str, _InMemoryDatabase] = {}
        self.admin = MagicMock()
        self.admin.command.return_value = {"ok": 1.0}

    def __getitem__(self, db_name: str) -> _InMemoryDatabase:
        if db_name not in self._dbs:
            self._dbs[db_name] = _InMemoryDatabase()
        return self._dbs[db_name]


class AuthorizedTestClient:
    """Wraps Flask test_client to inject Bearer JWT Authorization headers cleanly."""

    def __init__(self, inner_client, token: str, user: dict):
        self._client = inner_client
        self.token = token
        self.user = user

    def _with_auth(self, kwargs: dict) -> dict:
        hdrs = dict(kwargs.pop("headers", {}) or {})
        hdrs.setdefault("Authorization", f"Bearer {self.token}")
        kwargs["headers"] = hdrs
        return kwargs

    def get(self, *args, **kwargs):
        return self._client.get(*args, **self._with_auth(kwargs))

    def post(self, *args, **kwargs):
        return self._client.post(*args, **self._with_auth(kwargs))

    def put(self, *args, **kwargs):
        return self._client.put(*args, **self._with_auth(kwargs))

    def patch(self, *args, **kwargs):
        return self._client.patch(*args, **self._with_auth(kwargs))

    def delete(self, *args, **kwargs):
        return self._client.delete(*args, **self._with_auth(kwargs))


def create_authenticated_client(
    flask_app,
    *,
    email: str = "analyst@xrisk.io",
    password: str = "SecurePass123",
    name: str = "XRisk Analyst",
) -> AuthorizedTestClient:
    raw = flask_app.test_client()
    res = raw.post(
        "/api/v1/auth/register",
        json={"name": name, "email": email, "password": password},
    )
    if res.status_code == 409:
        res = raw.post(
            "/api/v1/auth/login",
            json={"email": email, "password": password},
        )
    assert res.status_code in (200, 201), f"Auth setup failed: {res.get_data(as_text=True)}"
    data = res.get_json()["data"]
    return AuthorizedTestClient(raw, data["access_token"], data["user"])


@pytest.fixture()
def app(tmp_path):
    flask_app = create_app("testing")
    flask_app.config["IMPORTED_DATASETS_DIR"] = str(tmp_path / "imported_datasets")
    mongo.init_app(flask_app, client=InMemoryMongoClient())
    yield flask_app


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def auth_client(app):
    return create_authenticated_client(app)
