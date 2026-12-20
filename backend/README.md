# XRisk Backend (`backend/`)

Modular Flask REST API for XRisk, structured around the application factory pattern (`app.create_app`) and a layered architecture:

`Routes (app/api/v1/routes/)` $\rightarrow$ `Controllers (app/api/v1/controllers/)` $\rightarrow$ `Services (app/services/)` $\rightarrow$ `Repositories (app/repositories/)` $\rightarrow$ `Database (app/database/)`

## Database Architecture (MongoDB)

- **Active Database Path (MongoDB / PyMongo 4.x):**
  - **Connection & Lifecycle (`app/database/mongo.py`):** Initializes an application-scoped `MongoClient` stored on `app.extensions["mongo_client"]` (using `connect=False`, `connectTimeoutMS`, and `serverSelectionTimeoutMS`). Provides `init_app`, `get_client`, `get_db`, `get_collection`, `ping_db`, and `close_client`, with dependency injection support for unit testing.
  - **Repository Layer (`app/repositories/mongo_repository.py`):** `MongoRepository` provides reusable document CRUD (`find_by_id`, `find_one`, `find_many`, `insert_one`, `update_by_id`, `delete_by_id`), BSON `ObjectId` validation (`to_object_id`) and JSON-safe serialization (`serialize_document`), and maps invalid IDs to `ValidationAPIError` (422), duplicate keys to `ConflictAPIError` (409), and connectivity errors to `ServiceUnavailableAPIError` (503).
  - **Health Check (`GET /api/v1/health`):** Verifies MongoDB reachability via `ping_db()`. Returns HTTP `200` when reachable (`database.status = "up"`) and HTTP `503` (`SERVICE_UNAVAILABLE`) when MongoDB is unreachable (`database.status = "down"`).
- **Legacy SQLite/SQL Infrastructure:**
  - `app/database/db.py` and `app/repositories/base_repository.py` (`BaseRepository`) are retained only as legacy SQLite/SQL infrastructure from Phase 1 and are not used by the active MongoDB application path.

## Environment Variables & Safe Defaults

Configured in `app/config.py` (see root `.env.example`):

| Variable | Default (`BaseConfig` / `DevelopmentConfig`) | `TestingConfig` Default | Description |
|---|---|---|---|
| `MONGO_URI` | `mongodb://localhost:27017` | `TEST_MONGO_URI` or `mongodb://localhost:27017` | MongoDB connection string (redacted via `SENSITIVE_KEYS`) |
| `MONGO_DB_NAME` | `xrisk_dev` | `TEST_MONGO_DB_NAME` or `xrisk_test` | Target MongoDB database name |
| `MONGO_CONNECT_TIMEOUT_MS` | `3000` | `3000` | Socket connection timeout in milliseconds |
| `MONGO_SERVER_SELECTION_TIMEOUT_MS` | `3000` | `3000` | Server selection timeout in milliseconds |

## Running Locally & Running Tests

From the repository root (`C:\Users\bindh\OneDrive\Desktop\project\xrisk`):

```powershell
# Install dependencies into backend/.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt

# Run the backend test suite (unit tests use mocked MongoClient; no live MongoDB required)
.\backend\.venv\Scripts\python.exe -m pytest -v

# Start the development server
.\backend\.venv\Scripts\python.exe backend/run.py
```
