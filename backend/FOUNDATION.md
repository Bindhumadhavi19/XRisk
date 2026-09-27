# XRisk Backend Foundation

A Flask backend foundation built with the application factory pattern,
versioned API, layered architecture (routes → controllers → services →
repositories → database), centralized error handling, structured
logging, and a consistent JSON response envelope.

No ML functionality is implemented yet — this is the foundation it
will be built on top of.

## Quickstart

```bash
cd xrisk_backend
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then edit .env with real values
python run.py
```

The API is now at `http://127.0.0.1:5000/api/v1/health`.

## Running tests

```bash
pip install -r requirements.txt   # includes pytest
pytest
```

## Project layout

```
xrisk_backend/
├── run.py                     Local dev entry point (loads .env, calls create_app)
├── requirements.txt
├── .env.example                Documents every environment variable; copy to .env
├── app/
│   ├── __init__.py             create_app() — the application factory
│   ├── config.py                Config classes (Base/Development/Testing/Production)
│   ├── extensions.py            Dependency-free CORS setup
│   ├── api/
│   │   └── v1/
│   │       ├── __init__.py      Builds the versioned blueprint (mounted at /api/v1)
│   │       ├── routes/          Thin route functions — dispatch only
│   │       ├── controllers/     Request/response orchestration, calls services
│   │       └── schemas/         Request/response schemas for this version
│   ├── services/                 Business logic, framework-agnostic, unit-testable
│   ├── repositories/            Data access layer (only layer that queries the DB)
│   ├── database/                 Connection management (sqlite3 for now)
│   ├── auth/                     Auth decorators (pattern only — no protected routes yet)
│   ├── errors/                   Exception hierarchy + centralized error handlers
│   └── utils/
│       ├── logging.py            Structured (JSON/plain) logging setup
│       ├── responses.py          success_response() / error_response() envelope
│       └── validation.py         Dependency-free schema-based request validation
└── tests/
    ├── conftest.py                app/client pytest fixtures
    ├── test_app_factory.py        Application startup
    ├── test_health_endpoint.py    Health endpoint
    ├── test_invalid_request.py    Invalid API requests (unknown route, wrong method)
    └── test_error_handling.py     Centralized error handling
```

## Request flow

```
Request → Route (app/api/v1/routes/) → Controller (app/api/v1/controllers/)
        → Service (app/services/) → Repository (app/repositories/) → Database
```

Routes never contain business logic — they call a controller function
and return its result. Controllers translate between HTTP and the
service layer. Services are plain Python, framework-agnostic, and take
their dependencies (e.g. a repository) so they're easy to unit test in
isolation. Repositories are the only layer allowed to touch the
database connection.

## Adding a new endpoint

1. Add a `Field`-based schema in `app/api/v1/schemas/` if the endpoint
   takes input.
2. Add business logic as a method on a new/existing class in
   `app/services/`.
3. Add a controller function in `app/api/v1/controllers/` that calls
   the service and returns `success_response(...)`.
4. Add a one-line route in `app/api/v1/routes/` that calls the
   controller, and register its blueprint in `app/api/v1/__init__.py`.
5. Raise `app.errors.exceptions.APIError` subclasses for expected
   failure cases (`NotFoundAPIError`, `ValidationAPIError`, etc.) —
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

Every error in the API — including 404s for unknown routes and 500s
for unhandled exceptions — is normalized to this shape by
`app/errors/handlers.py`. Unhandled exceptions are logged in full
server-side but only ever return a generic message to the client.

## Configuration & secrets

All configuration is read from environment variables in
`app/config.py` (see `.env.example` for the full list). No secret
*values* are hard-coded. `BaseConfig.SENSITIVE_KEYS` documents which
config keys must never appear in an API response; the health endpoint
returns only `status`, `version`, `environment`, and `uptime_seconds`.

## Notes on dependencies

This foundation intentionally avoids `Flask-SQLAlchemy`, `marshmallow`,
and `flask-cors` so it runs with just `Flask` and `python-dotenv`:

- `app/database/db.py` wraps stdlib `sqlite3` behind the same interface
  a real ORM-backed version would expose to repositories.
- `app/utils/validation.py` implements a minimal `Schema`/`Field`
  pattern with the same shape as `marshmallow.Schema.load()`.
- `app/extensions.py` implements CORS via `before_request`/
  `after_request` hooks driven by `CORS_ORIGINS`/`CORS_SUPPORTS_CREDENTIALS`.

Swap any of these for the "real" library later by editing only that
one file — routes, controllers, and services are unaffected.
