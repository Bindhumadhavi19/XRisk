# XRisk

**An Explainable Machine Learning Framework for Reliable Risk Prediction**

XRisk is a domain-flexible framework for structured-data risk prediction. It combines a
common application infrastructure with domain-specific preprocessing/model configuration,
a shared explainability layer (SHAP + LIME), and a shared, evidence-based reliability
layer — rather than claiming one universal model can accurately predict every kind of risk.

> **Status:** Architecture approved. Application code has not been implemented yet.
> This repository currently contains the project scaffold, environment configuration,
> and documentation structure only.

---

## Project Structure

```
xrisk/
├── backend/            Flask REST API (layered: api → services → repositories/ml)
│   ├── api/              Route handlers (thin — no business logic)
│   ├── services/          Business logic layer
│   ├── repositories/       MongoDB data access layer
│   ├── ml/                 Preprocessing, models, explainability, reliability, domain profiles
│   ├── reporting/           Report assembly (reads persisted results only)
│   ├── core/                Config, logging, error handling, security
│   ├── storage/              Storage backend abstraction (local / S3)
│   ├── schemas/               Request/response + DB validation schemas
│   └── workers/                Async job execution
│
├── frontend/            React + Vite SPA
│   └── src/
│       ├── pages/              Route-level views
│       ├── components/          Reusable presentational components
│       ├── features/             Feature-sliced logic (dataset, training, prediction, ...)
│       ├── api/                    Typed API client
│       ├── hooks/, context/, utils/
│
├── database/           Schema definitions, migrations, seed data
├── tests/              backend/ ml/ frontend/ integration/
├── documentation/       architecture/ api/ ml/ security/ screenshots/
├── notebooks/           exploration/ experiments/  (research only — not production code)
├── configuration/       Shared config files
└── storage/             Local dataset/artifact storage for dev (gitignored — see below)
```

## Technology Stack

| Layer | Technology |
|---|---|
| Frontend | React, Vite |
| Backend | Python, Flask, REST |
| Database | MongoDB |
| ML | NumPy, Pandas, scikit-learn, XGBoost |
| Explainability | SHAP, LIME |
| Tooling | Git, Postman, MongoDB Compass, Jupyter |

## Getting Started

Application code is not yet implemented. Once the initial backend/frontend scaffolds land:

```bash
# Backend
cp .env.example .env        # fill in real values — .env is gitignored
# (setup instructions to follow once backend dependencies are added)

# Frontend
cd frontend
# (setup instructions to follow once frontend scaffold is added)
```

## Environment Variables

All required environment variables are documented in [`.env.example`](./.env.example).
Copy it to `.env` and fill in real values locally. `.env` is gitignored and must never
be committed. No credentials, secrets, or connection strings are hardcoded anywhere
in this repository.

## Data & Model Artifacts

Raw datasets and trained model artifacts are **not** committed to this repository
(see [`.gitignore`](./.gitignore)). They are written to `storage/` locally during
development (also gitignored) and, in later phases, to an external object store.
If a small reference dataset or artifact is ever intentionally needed in version
control (e.g., a fixture for tests), it is added deliberately and explicitly
rather than by loosening the ignore rules.

## Documentation

See [`documentation/`](./documentation/) for the architecture specification, API
documentation, ML/explainability/reliability methodology, and security documentation
as they are added.

## Branching Strategy

See [`documentation/architecture/BRANCHING.md`](./documentation/architecture/BRANCHING.md).

## License

TBD.
