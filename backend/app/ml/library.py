"""
Multi-sector Dataset Library and persistent dataset storage for XRisk.

Supports all 12 industry sectors:
1. Healthcare
2. Finance & Banking
3. Education
4. Government & Public Services
5. Cybersecurity
6. Environment & Climate
7. Manufacturing & Industry
8. Agriculture
9. Transportation & Logistics
10. Energy
11. Retail & E-commerce
12. Other / Custom

Built-in demonstration datasets are dynamically inspected from `storage/datasets/`.
User-uploaded and URL-imported datasets are persisted on disk under
`storage/datasets/imported/` (keeping large raw CSV files out of MongoDB documents)
while indexing metadata on disk and mirroring metadata to MongoDB when available.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any
import uuid

from flask import current_app, has_app_context

from app.errors.exceptions import NotFoundAPIError, ValidationAPIError
from app.ml.dataset import (
    MIN_DATASET_ROWS,
    parse_csv_bytes,
    parse_csv_text,
    validate_and_prepare_dataset,
)
from app.ml.risk_mapping import build_column_schema

_DEFAULT_REPO_DATASETS_DIR = (
    Path(__file__).resolve().parents[3] / "storage" / "datasets"
)
_DATASETS_DIR = _DEFAULT_REPO_DATASETS_DIR
_BUILTIN_DATASETS_DIR = Path(__file__).resolve().parents[2] / "storage" / "datasets"
_DEFAULT_IMPORTED_DIR = _DATASETS_DIR / "imported"
_MANIFEST_LOCK = threading.RLock()

SECTOR_DEFINITIONS: list[dict[str, Any]] = [
    {
        "id": "healthcare",
        "name": "Healthcare",
        "short_desc": "Clinical outcomes, hospital readmission risk, and patient triage analytics.",
        "example_tasks": [
            "30-day readmission risk classification",
            "Clinical risk stratification",
            "Length-of-stay or outcome prediction",
        ],
    },
    {
        "id": "finance",
        "name": "Finance & Banking",
        "short_desc": "Credit default modeling, expected loss regression, and transaction exposure.",
        "example_tasks": [
            "Expected credit loss (USD) regression",
            "Loan default probability estimation",
            "Transaction anomaly & risk scoring",
        ],
    },
    {
        "id": "education",
        "name": "Education",
        "short_desc": "Student retention, dropout early-warning, and academic performance modeling.",
        "example_tasks": [
            "Student dropout risk classification",
            "Course completion forecasting",
            "Academic outcome regression",
        ],
    },
    {
        "id": "government",
        "name": "Government & Public Services",
        "short_desc": "Municipal service demand forecasting, resource allocation, and civic operations.",
        "example_tasks": [
            "Monthly civic service demand regression",
            "Emergency response resource planning",
            "Public program outcome evaluation",
        ],
    },
    {
        "id": "cybersecurity",
        "name": "Cybersecurity",
        "short_desc": "Network telemetry analysis, intrusion classification, and threat anomaly detection.",
        "example_tasks": [
            "Network intrusion detection",
            "Suspicious authentication risk scoring",
            "Threat severity classification",
        ],
    },
    {
        "id": "environment",
        "name": "Environment & Climate",
        "short_desc": "Air quality indices, emissions monitoring, and environmental hazard modeling.",
        "example_tasks": [
            "Urban Air Quality Index (AQI) regression",
            "Particulate hazard threshold warning",
            "Climate exposure modeling",
        ],
    },
    {
        "id": "manufacturing",
        "name": "Manufacturing & Industry",
        "short_desc": "Predictive maintenance, sensor telemetry diagnostics, and defect classification.",
        "example_tasks": [
            "CNC equipment failure prediction",
            "Production line defect classification",
            "Remaining useful life estimation",
        ],
    },
    {
        "id": "agriculture",
        "name": "Agriculture",
        "short_desc": "Crop yield estimation, soil/weather risk modeling, and agronomic forecasting.",
        "example_tasks": [
            "Crop yield (tons/hectare) regression",
            "Drought or disease risk classification",
            "Irrigation efficiency modeling",
        ],
    },
    {
        "id": "transportation",
        "name": "Transportation & Logistics",
        "short_desc": "Supply-chain shipment delay classification, port congestion, and fleet routing risk.",
        "example_tasks": [
            "Shipment delivery delay classification",
            "Transit time variance regression",
            "Freight disruption risk scoring",
        ],
    },
    {
        "id": "energy",
        "name": "Energy",
        "short_desc": "Grid peak-load forecasting, renewable generation balance, and transformer health.",
        "example_tasks": [
            "Peak grid load (MW) regression",
            "Substation overload classification",
            "Energy consumption forecasting",
        ],
    },
    {
        "id": "retail",
        "name": "Retail & E-commerce",
        "short_desc": "Customer churn prediction, return-rate risk, and inventory demand forecasting.",
        "example_tasks": [
            "Customer churn classification",
            "Order return-risk modeling",
            "Seasonal demand forecasting",
        ],
    },
    {
        "id": "custom",
        "name": "Other / Custom",
        "short_desc": "User-defined tabular datasets and custom risk prediction tasks from any domain.",
        "example_tasks": [
            "Custom binary or multiclass classification",
            "Custom continuous target regression",
            "Cross-domain tabular risk benchmarking",
        ],
    },
]

CANONICAL_SECTORS: list[str] = [s["name"] for s in SECTOR_DEFINITIONS]

_SECTOR_ALIASES: dict[str, str] = {
    "healthcare": "Healthcare",
    "finance": "Finance & Banking",
    "finance & banking": "Finance & Banking",
    "banking": "Finance & Banking",
    "education": "Education",
    "government": "Government & Public Services",
    "government & public services": "Government & Public Services",
    "public services": "Government & Public Services",
    "cybersecurity": "Cybersecurity",
    "cyber": "Cybersecurity",
    "environment": "Environment & Climate",
    "environment & climate": "Environment & Climate",
    "climate": "Environment & Climate",
    "manufacturing": "Manufacturing & Industry",
    "manufacturing & industry": "Manufacturing & Industry",
    "industry": "Manufacturing & Industry",
    "agriculture": "Agriculture",
    "transportation": "Transportation & Logistics",
    "transportation & logistics": "Transportation & Logistics",
    "logistics": "Transportation & Logistics",
    "energy": "Energy",
    "retail": "Retail & E-commerce",
    "retail & e-commerce": "Retail & E-commerce",
    "ecommerce": "Retail & E-commerce",
    "other": "Other / Custom",
    "custom": "Other / Custom",
    "other / custom": "Other / Custom",
}


def normalize_sector_name(sector: str | None) -> str:
    """Validate and normalize a sector name to one of the 12 canonical sectors."""
    if not sector or not isinstance(sector, str) or not sector.strip():
        return "Other / Custom"
    cleaned = sector.strip()
    mapped = _SECTOR_ALIASES.get(cleaned.lower())
    if mapped:
        return mapped
    raise ValidationAPIError(
        f"Unsupported sector '{cleaned}'. Choose one of the 12 supported XRisk sectors.",
        details={"sector": cleaned, "supported_sectors": CANONICAL_SECTORS},
    )


DATASET_CATALOG_DEFINITIONS: list[dict[str, Any]] = [
    {
        "id": "healthcare_clinical_risk",
        "name": "Hospital Readmission Risk Cohort",
        "sector": "Healthcare",
        "filename": "healthcare_clinical_risk.csv",
        "target_column": "readmission_risk",
        "task_type": "classification",
        "description": (
            "Clinical vitals and patient history records (age, systolic BP, BMI, "
            "cholesterol, smoking, and diabetes status) for 30-day readmission risk classification."
        ),
        "source": "XRisk Built-in Benchmark Suite (Synthetic Demonstration Data)",
        "license": "CC0 1.0 Public Domain — Synthetic Demonstration Data",
        "is_synthetic": True,
        "origin": "built_in",
    },
    {
        "id": "financial_credit_loss",
        "name": "Commercial Loan Expected Credit Loss",
        "sector": "Finance & Banking",
        "filename": "financial_credit_loss.csv",
        "target_column": "expected_loss_usd",
        "task_type": "regression",
        "description": (
            "Credit portfolio exposures with debt-to-income ratio, revolving credit "
            "utilization, account tenure, and industry tier to estimate expected loss in USD."
        ),
        "source": "XRisk Built-in Benchmark Suite (Synthetic Demonstration Data)",
        "license": "CC0 1.0 Public Domain — Synthetic Demonstration Data",
        "is_synthetic": True,
        "origin": "built_in",
    },
    {
        "id": "education_dropout_risk",
        "name": "Higher-Education Student Dropout Risk",
        "sector": "Education",
        "filename": "education_dropout_risk.csv",
        "target_column": "dropout_risk",
        "task_type": "classification",
        "description": (
            "Academic retention records capturing attendance rate, prior-term GPA, "
            "failed course count, weekly study hours, and scholarship status."
        ),
        "source": "XRisk Built-in Benchmark Suite (Synthetic Demonstration Data)",
        "license": "CC0 1.0 Public Domain — Synthetic Demonstration Data",
        "is_synthetic": True,
        "origin": "built_in",
    },
    {
        "id": "government_service_demand",
        "name": "Municipal Public Service Demand Forecast",
        "sector": "Government & Public Services",
        "filename": "government_service_demand.csv",
        "target_column": "monthly_service_requests",
        "task_type": "regression",
        "description": (
            "District population, unemployment rate, elderly demographic share, digital portal "
            "adoption, and transit access tier for forecasting monthly civic service volume."
        ),
        "source": "XRisk Built-in Benchmark Suite (Synthetic Demonstration Data)",
        "license": "CC0 1.0 Public Domain — Synthetic Demonstration Data",
        "is_synthetic": True,
        "origin": "built_in",
    },
    {
        "id": "cybersecurity_intrusion_risk",
        "name": "Network Traffic Intrusion Detection",
        "sector": "Cybersecurity",
        "filename": "cybersecurity_intrusion_risk.csv",
        "target_column": "intrusion_detected",
        "task_type": "classification",
        "description": (
            "Network flow telemetry including packet rate per second, failed authentication "
            "attempts, transfer volume, protocol type, and port-scan indicators."
        ),
        "source": "XRisk Built-in Benchmark Suite (Synthetic Demonstration Data)",
        "license": "CC0 1.0 Public Domain — Synthetic Demonstration Data",
        "is_synthetic": True,
        "origin": "built_in",
    },
    {
        "id": "environment_air_quality_index",
        "name": "Urban Air Quality & Particulate Risk Index",
        "sector": "Environment & Climate",
        "filename": "environment_air_quality_index.csv",
        "target_column": "aqi_risk_index",
        "task_type": "regression",
        "description": (
            "Environmental monitoring station measurements (PM2.5, NO2 concentration, "
            "wind speed, relative humidity, and urban zone type) for AQI risk regression."
        ),
        "source": "XRisk Built-in Benchmark Suite (Synthetic Demonstration Data)",
        "license": "CC0 1.0 Public Domain — Synthetic Demonstration Data",
        "is_synthetic": True,
        "origin": "built_in",
    },
    {
        "id": "manufacturing_equipment_failure",
        "name": "Industrial CNC Predictive Maintenance",
        "sector": "Manufacturing & Industry",
        "filename": "manufacturing_equipment_failure.csv",
        "target_column": "failure_risk",
        "task_type": "classification",
        "description": (
            "Industrial sensor telemetry (spindle temperature, vibration velocity, "
            "cumulative operating hours, torque, and shift schedule) for failure prediction."
        ),
        "source": "XRisk Built-in Benchmark Suite (Synthetic Demonstration Data)",
        "license": "CC0 1.0 Public Domain — Synthetic Demonstration Data",
        "is_synthetic": True,
        "origin": "built_in",
    },
    {
        "id": "agriculture_crop_yield",
        "name": "Regional Crop Yield & Agronomic Risk",
        "sector": "Agriculture",
        "filename": "agriculture_crop_yield.csv",
        "target_column": "yield_tons_per_hectare",
        "task_type": "regression",
        "description": (
            "Seasonal rainfall, soil nitrogen concentration, average temperature, irrigation "
            "method, and seed variety for agricultural crop yield estimation."
        ),
        "source": "XRisk Built-in Benchmark Suite (Synthetic Demonstration Data)",
        "license": "CC0 1.0 Public Domain — Synthetic Demonstration Data",
        "is_synthetic": True,
        "origin": "built_in",
    },
    {
        "id": "logistics_delivery_delay",
        "name": "Supply-Chain Freight Delivery Delay Risk",
        "sector": "Transportation & Logistics",
        "filename": "logistics_delivery_delay.csv",
        "target_column": "delivery_delayed",
        "task_type": "classification",
        "description": (
            "Route distance, weather severity index, port congestion hours, carrier tier, "
            "and cargo category for predicting on-time vs. delayed shipments."
        ),
        "source": "XRisk Built-in Benchmark Suite (Synthetic Demonstration Data)",
        "license": "CC0 1.0 Public Domain — Synthetic Demonstration Data",
        "is_synthetic": True,
        "origin": "built_in",
    },
    {
        "id": "energy_grid_consumption",
        "name": "Regional Power Grid Peak Load Forecast",
        "sector": "Energy",
        "filename": "energy_grid_consumption.csv",
        "target_column": "peak_load_mw",
        "task_type": "regression",
        "description": (
            "Ambient temperature, industrial activity index, renewable generation share, "
            "grid zone, and day type for forecasting peak electrical load in megawatts (MW)."
        ),
        "source": "XRisk Built-in Benchmark Suite (Synthetic Demonstration Data)",
        "license": "CC0 1.0 Public Domain — Synthetic Demonstration Data",
        "is_synthetic": True,
        "origin": "built_in",
    },
    {
        "id": "retail_customer_churn",
        "name": "E-Commerce Customer Churn & Retention",
        "sector": "Retail & E-commerce",
        "filename": "retail_customer_churn.csv",
        "target_column": "customer_churned",
        "task_type": "classification",
        "description": (
            "Customer tenure, monthly spend, 90-day support ticket count, return rate "
            "percentage, and membership tier for customer churn risk prediction."
        ),
        "source": "XRisk Built-in Benchmark Suite (Synthetic Demonstration Data)",
        "license": "CC0 1.0 Public Domain — Synthetic Demonstration Data",
        "is_synthetic": True,
        "origin": "built_in",
    },
    {
        "id": "custom_general_risk_benchmark",
        "name": "Cross-Domain Operational Risk Template",
        "sector": "Other / Custom",
        "filename": "custom_general_risk_benchmark.csv",
        "target_column": "risk_flag",
        "task_type": "classification",
        "description": (
            "General-purpose operational risk dataset (anomaly score, utilization ratio, "
            "30-day incident count, operational region, and control tier) for custom workflows."
        ),
        "source": "XRisk Built-in Benchmark Suite (Synthetic Demonstration Data)",
        "license": "CC0 1.0 Public Domain — Synthetic Demonstration Data",
        "is_synthetic": True,
        "origin": "built_in",
    },
]

_CATALOG_BY_ID = {item["id"]: item for item in DATASET_CATALOG_DEFINITIONS}


def _get_imported_dir() -> Path:
    if has_app_context() and current_app.config.get("IMPORTED_DATASETS_DIR"):
        path = Path(current_app.config["IMPORTED_DATASETS_DIR"])
    elif _DATASETS_DIR != _DEFAULT_REPO_DATASETS_DIR:
        path = _DATASETS_DIR / "imported"
    elif _DEFAULT_REPO_DATASETS_DIR.is_dir():
        path = _DEFAULT_IMPORTED_DIR
    elif os.environ.get("STORAGE_LOCAL_PATH"):
        path = Path(os.environ["STORAGE_LOCAL_PATH"]) / "datasets" / "imported"
    elif _BUILTIN_DATASETS_DIR.is_dir():
        path = _BUILTIN_DATASETS_DIR / "imported"
    else:
        path = Path(tempfile.gettempdir()) / "xrisk_datasets_imported"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _manifest_path() -> Path:
    return _get_imported_dir() / "manifest.json"


def _load_imported_manifest() -> list[dict[str, Any]]:
    with _MANIFEST_LOCK:
        mpath = _manifest_path()
        if not mpath.is_file():
            return []
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []


def _save_imported_manifest(entries: list[dict[str, Any]]) -> None:
    with _MANIFEST_LOCK:
        mpath = _manifest_path()
        tmp_path = mpath.with_name(f".{mpath.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        os.replace(tmp_path, mpath)


def _mirror_metadata_to_mongo(entry: dict[str, Any]) -> None:
    """Best-effort metadata registration in MongoDB without storing raw CSV content."""
    if not has_app_context():
        return
    try:
        from app.database.mongo import get_db

        db = get_db()
        doc = {k: v for k, v in entry.items() if k != "preview_rows"}
        db["datasets_catalog"].update_one(
            {"dataset_id": entry["id"]},
            {"$set": doc},
            upsert=True,
        )
    except Exception:
        # Non-blocking when MongoDB is mocked or unavailable
        pass


def _read_dataset_file(
    entry: dict[str, Any],
) -> tuple[str, list[str], list[dict[str, Any]]]:
    if entry.get("origin") in ("uploaded", "external_url"):
        file_path = _get_imported_dir() / entry["filename"]
    else:
        file_path = _DATASETS_DIR / entry["filename"]
        if (
            not file_path.is_file()
            and _DATASETS_DIR == _DEFAULT_REPO_DATASETS_DIR
            and (_BUILTIN_DATASETS_DIR / entry["filename"]).is_file()
        ):
            file_path = _BUILTIN_DATASETS_DIR / entry["filename"]

    if not file_path.is_file():
        raise NotFoundAPIError(
            f"Dataset file '{entry['filename']}' was not found on disk."
        )
    csv_text = file_path.read_text(encoding="utf-8")
    headers, rows = parse_csv_text(csv_text)
    return csv_text, headers, rows


def _format_dataset_item(
    entry: dict[str, Any],
    headers: list[str],
    rows: list[dict[str, Any]],
    *,
    include_preview: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": entry["id"],
        "name": entry["name"],
        "sector": entry["sector"],
        "filename": entry["filename"],
        "target_column": entry["target_column"],
        "task_type": entry["task_type"],
        "description": entry["description"],
        "source": entry["source"],
        "source_url": entry.get("source_url"),
        "license": entry["license"],
        "is_synthetic": bool(entry.get("is_synthetic", False)),
        "origin": entry.get("origin", "built_in"),
        "created_at": entry.get("created_at"),
        "row_count": len(rows),
        "column_count": len(headers),
        "headers": headers,
        "column_schema": build_column_schema(headers, rows),
    }
    if include_preview:
        payload["preview_rows"] = rows[:8]
    return payload


def list_sectors_summary(datasets: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Return metadata for all 12 sectors along with dataset counts."""
    if datasets is None:
        datasets = list_library_datasets()
    counts_by_sector: dict[str, int] = {}
    for ds in datasets:
        sec = ds.get("sector", "Other / Custom")
        counts_by_sector[sec] = counts_by_sector.get(sec, 0) + 1

    result: list[dict[str, Any]] = []
    for sec_def in SECTOR_DEFINITIONS:
        name = sec_def["name"]
        result.append(
            {
                "id": sec_def["id"],
                "name": name,
                "short_desc": sec_def["short_desc"],
                "example_tasks": sec_def["example_tasks"],
                "dataset_count": counts_by_sector.get(name, 0),
            }
        )
    return result


def _is_entry_accessible(entry: dict[str, Any], user_id: str | None) -> bool:
    if entry.get("origin", "built_in") == "built_in":
        return True
    if user_id is None:
        return False
    return entry.get("owner_id") == str(user_id)


def list_library_datasets(*, user_id: str | None = None) -> list[dict[str, Any]]:
    """Return metadata for all 12 built-in datasets plus imported datasets owned by `user_id`."""
    items: list[dict[str, Any]] = []
    for entry in DATASET_CATALOG_DEFINITIONS:
        _, headers, rows = _read_dataset_file(entry)
        items.append(_format_dataset_item(entry, headers, rows, include_preview=False))

    for imported_entry in _load_imported_manifest():
        if not _is_entry_accessible(imported_entry, user_id):
            continue
        try:
            _, headers, rows = _read_dataset_file(imported_entry)
            items.append(
                _format_dataset_item(
                    imported_entry, headers, rows, include_preview=False
                )
            )
        except Exception:
            continue

    return items


def _find_entry_by_id(
    dataset_id: str, *, user_id: str | None = None
) -> dict[str, Any]:
    key = (dataset_id or "").strip()
    if key in _CATALOG_BY_ID:
        return _CATALOG_BY_ID[key]

    for entry in _load_imported_manifest():
        if entry.get("id") == key and _is_entry_accessible(entry, user_id):
            return entry

    raise NotFoundAPIError(
        f"Dataset '{key}' was not found in the XRisk Dataset Library.",
        details={"dataset_id": key},
    )


def get_library_dataset(
    dataset_id: str, *, user_id: str | None = None
) -> dict[str, Any]:
    """Return full metadata and preview rows for an accessible built-in or imported dataset."""
    entry = _find_entry_by_id(dataset_id, user_id=user_id)
    _, headers, rows = _read_dataset_file(entry)
    return _format_dataset_item(entry, headers, rows, include_preview=True)


def load_library_dataset_csv(
    dataset_id: str, *, user_id: str | None = None
) -> tuple[dict[str, Any], str]:
    """Return `(entry_metadata, raw_csv_text)` for an accessible built-in or imported dataset."""
    entry = _find_entry_by_id(dataset_id, user_id=user_id)
    csv_text, _, _ = _read_dataset_file(entry)
    return entry, csv_text


def import_dataset_to_library(
    *,
    name: str,
    sector: str,
    description: str = "",
    target_column: str = "",
    task_type: str = "auto",
    csv_bytes: bytes | None = None,
    csv_text: str | None = None,
    filename: str = "imported_dataset.csv",
    origin: str = "uploaded",
    source_url: str | None = None,
    owner_id: str | None = None,
) -> dict[str, Any]:
    """
    Validate, store on disk, and register a user-uploaded or URL-imported CSV dataset
    in the persistent XRisk Dataset Library, scoped to `owner_id`.
    """
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValidationAPIError(
            "Dataset name is required when adding a dataset to the library.",
            details={"name": "Provide a descriptive dataset name."},
        )

    normalized_sector = normalize_sector_name(sector)

    if csv_bytes is not None:
        headers, rows = parse_csv_bytes(csv_bytes, filename=filename)
        raw_csv_text = csv_bytes.decode("utf-8-sig")
    elif csv_text is not None:
        headers, rows = parse_csv_text(csv_text)
        raw_csv_text = csv_text
    else:
        raise ValidationAPIError(
            "CSV content is required to import a dataset.",
            details={"dataset": "Provide a CSV file or valid CSV URL."},
        )

    if len(rows) < MIN_DATASET_ROWS:
        raise ValidationAPIError(
            f"Dataset requires at least {MIN_DATASET_ROWS} data rows; found {len(rows)}.",
            details={"min_required_rows": MIN_DATASET_ROWS, "actual_rows": len(rows)},
        )

    chosen_target = (target_column or "").strip() or headers[-1]
    _, _, _, resolved_task = validate_and_prepare_dataset(
        headers=headers,
        rows=rows,
        target_column=chosen_target,
        requested_task_type=task_type or "auto",
    )

    slug = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_")[:32] or "dataset"
    short_uid = uuid.uuid4().hex[:8]
    dataset_id = f"user_{slug}_{short_uid}"
    stored_filename = f"{dataset_id}.csv"

    imported_dir = _get_imported_dir()
    file_path = imported_dir / stored_filename
    file_path.write_text(raw_csv_text, encoding="utf-8")

    created_at = datetime.now(timezone.utc).isoformat()
    source_label = (
        f"Imported from Public URL ({source_url})"
        if origin == "external_url" and source_url
        else f"User Uploaded CSV ({filename})"
    )

    entry: dict[str, Any] = {
        "id": dataset_id,
        "owner_id": str(owner_id) if owner_id else None,
        "name": clean_name,
        "sector": normalized_sector,
        "filename": stored_filename,
        "original_filename": filename,
        "target_column": chosen_target,
        "task_type": resolved_task,
        "description": (description or "").strip()
        or f"User-imported {normalized_sector} dataset ({len(rows)} rows, {len(headers)} columns).",
        "source": source_label,
        "source_url": source_url,
        "license": "User-Provided Dataset (Subject to Original Source License)",
        "is_synthetic": False,
        "origin": origin if origin in ("uploaded", "external_url") else "uploaded",
        "created_at": created_at,
    }

    with _MANIFEST_LOCK:
        manifest = _load_imported_manifest()
        manifest.insert(0, entry)
        _save_imported_manifest(manifest)
    _mirror_metadata_to_mongo(entry)

    return _format_dataset_item(entry, headers, rows, include_preview=True)


def delete_imported_dataset(
    dataset_id: str, *, user_id: str | None = None
) -> dict[str, Any]:
    """
    Safely remove a user-uploaded or URL-imported dataset owned by `user_id`.
    Built-in benchmark datasets cannot be deleted.
    """
    key = (dataset_id or "").strip()
    if key in _CATALOG_BY_ID:
        raise ValidationAPIError(
            f"Built-in dataset '{key}' is part of the core XRisk benchmark library and cannot be deleted.",
            details={"dataset_id": key, "origin": "built_in"},
        )

    with _MANIFEST_LOCK:
        manifest = _load_imported_manifest()
        target_entry: dict[str, Any] | None = None
        remaining: list[dict[str, Any]] = []
        for entry in manifest:
            if (
                entry.get("id") == key
                and target_entry is None
                and _is_entry_accessible(entry, user_id)
            ):
                target_entry = entry
            else:
                remaining.append(entry)

        if target_entry is None:
            raise NotFoundAPIError(
                f"Dataset '{key}' was not found in the imported dataset library.",
                details={"dataset_id": key},
            )

        _save_imported_manifest(remaining)

    filename = target_entry.get("filename")
    if isinstance(filename, str) and filename:
        file_path = _get_imported_dir() / filename
        try:
            if file_path.exists():
                file_path.unlink()
        except Exception:
            pass

    return {
        "deleted_id": key,
        "name": target_entry.get("name", key),
        "origin": target_entry.get("origin", "uploaded"),
    }

