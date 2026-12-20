# XRisk Backend Foundation

A Flask backend foundation built with the application factory pattern,
versioned API, layered architecture (routes → controllers → services →
repositories → database), centralized error handling, structured
logging, and a consistent JSON response envelope.

No ML functionality is implemented yet — this is the foundation it
will be built on top of.

## Quickstart

From the repository root:

```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
Copy-Item .env.example .env   # edit .env with local configuration values
python backend/run.py
```

The health endpoint is available at `http://127.0.0.1:5000/api/v1/health`.

## Running tests

From the repository root:

```powershell
.\backend\.venv\Scripts\python.exe -m pytest -v
```

All unit tests run isolated using injected/mocked `MongoClient` instances and do not require a live MongoDB server.

## Project layout

```
backend/
├── run.py                          Local dev entry point (loads .env, calls create_app)
├── requirements.txt
├── app/
│   ├── __init__.py                 create_app() — the application factory
│   ├── config.py                   Config classes (Base/Development/Testing/Production)
│   ├── extensions.py               Dependency-free CORS setup
│   ├── api/
│   │   └── v1/
│   │       ├── __init__.py         Builds the versioned blueprint (mounted at /api/v1)
│   │       ├── routes/             Thin route functions — dispatch only
│   │       ├── controllers/        Request/response orchestration, calls services
│   │       └── schemas/            Request/response schemas for this version
│   ├── services/                   Business logic (e.g. HealthService)
│   ├── repositories/
│   │   ├── mongo_repository.py     Active MongoDB CRUD + ObjectId validation/serialization
│   │   └── base_repository.py      Legacy SQLite/SQL repository (retained, inactive)
│   ├── database/
│   │   ├── mongo.py                Active app-scoped PyMongo client & connection helpers
│   │   └── db.py                   Legacy sqlite3 helper (retained, inactive)
│   ├── auth/                       Auth decorators (pattern only — no protected routes yet)
│   ├── errors/                     Exception hierarchy + centralized error handlers
│   └── utils/
│       ├── logging.py              Structured (JSON/plain) logging setup
│       ├── responses.py            success_response() / error_response() envelope
│       └── validation.py           Dependency-free schema-based request validation
└── ../tests/backend/
    ├── conftest.py                 app/client pytest fixtures (injects mocked MongoClient)
    ├── test_app_factory.py         Application startup
    ├── test_health_endpoint.py     Health endpoint & MongoDB reachability checks
    ├── test_invalid_request.py     Invalid API requests (unknown route, wrong method)
    ├── test_error_handling.py      Centralized error handling
    ├── test_mongo_database.py      MongoDB config, client lifecycle, ping_db & error redaction
    └── test_mongo_repository.py    MongoRepository CRUD, ObjectId & error mapping
```

## Request flow

```
Request → Route (app/api/v1/routes/) → Controller (app/api/v1/controllers/)
        → Service (app/services/) → MongoRepository (app/repositories/mongo_repository.py)
        → MongoDB (app/database/mongo.py)
```

Routes never contain business logic — they call a controller function
and return its result. Controllers translate between HTTP and the
service layer. Services are plain Python, framework-agnostic, and take
their dependencies (e.g. a repository or ping callable) so they're easy to unit test in
isolation. Repositories are the only layer allowed to touch the
database collection.

## Adding a new endpoint

1. Add a `Field`-based schema in `app/api/v1/schemas/` if the endpoint
   takes input.
2. Subclass `MongoRepository` (with `collection_name = "..."`) in
   `app/repositories/` if database persistence is needed.
3. Add business logic as a method on a new/existing class in
   `app/services/`.
4. Add a controller function in `app/api/v1/controllers/` that calls
   the service and returns `success_response(...)`.
5. Add a one-line route in `app/api/v1/routes/` that calls the
   controller, and register its blueprint in `app/api/v1/__init__.py`.
6. Raise `app.errors.exceptions.APIError` subclasses for expected
   failure cases (`NotFoundAPIError`, `ValidationAPIError`,
   `ConflictAPIError`, `ServiceUnavailableAPIError`, etc.) —
   they're translated into the standard error envelope automatically.

## Adding a v2 API

Create `app/api/v2/` mirroring the structure of `v1/`, add a
`create_v2_blueprint()`, and register it in `app/__init__.py` under
its own prefix (e.g. `/api/v2`). `v1` is untouched.

## Response envelope

Success:
```json
{ "success": true, "data": { ... }, "message": "optional" }
```

Error:
```json
{ "success": false, "error": { "code": "NOT_FOUND", "message": "...", "details": { ... } } }
```

Every error in the API — including 404s for unknown routes, 503s for
database unavailability, and 500s for unhandled exceptions — is normalized to this shape by
`app/errors/handlers.py`. Unhandled exceptions and database driver errors are sanitized so credentials, URIs, and internal details are never returned to the client.

## Configuration & secrets

All configuration is read from environment variables in
`app/config.py` (see `.env.example` for the full list). No secret
*values* are hard-coded. `BaseConfig.SENSITIVE_KEYS` (`SECRET_KEY`, `JWT_SECRET_KEY`, `DATABASE_URL`, `MONGO_URI`, `API_KEY`) documents which
config keys must never appear in an API response.

MongoDB configuration keys and defaults:
- `MONGO_URI`: defaults to `mongodb://localhost:27017` (`TEST_MONGO_URI` in testing)
- `MONGO_DB_NAME`: defaults to `xrisk_dev` (`TEST_MONGO_DB_NAME` / `xrisk_test` in testing)
- `MONGO_CONNECT_TIMEOUT_MS`: defaults to `3000`
- `MONGO_SERVER_SELECTION_TIMEOUT_MS`: defaults to `3000`

The `/api/v1/health` endpoint checks MongoDB reachability via `ping_db()` and returns only `status`, `version`, `environment`, `uptime_seconds`, and `database` (`{"status": "up"|"down", "reachable": true|false}`), returning HTTP `200` when healthy and HTTP `503` (`SERVICE_UNAVAILABLE`) when MongoDB is unreachable.

## Database & dependency notes

- **Active MongoDB layer (`pymongo>=4.0,<5.0`):** `app/database/mongo.py` manages an application-scoped `MongoClient` stored in `app.extensions["mongo_client"]`, and `app/repositories/mongo_repository.py` provides `MongoRepository` for document CRUD and `ObjectId` serialization.
- **Legacy SQLite layer:** `app/database/db.py` and `app/repositories/base_repository.py` (`BaseRepository`) remain in the repository as legacy SQLite/SQL infrastructure and are not used by the active MongoDB application path.
- **Validation & CORS:** `app/utils/validation.py` implements a minimal `Schema`/`Field` pattern, and `app/extensions.py` implements CORS via `before_request`/`after_request` hooks driven by `CORS_ORIGINS`/`CORS_SUPPORTS_CREDENTIALS`.
