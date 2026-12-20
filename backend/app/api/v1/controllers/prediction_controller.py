"""
Prediction and dataset library controller.

Handles HTTP request parsing for:
- Local CSV uploads (`multipart/form-data` or `csv_text` JSON)
- Public CSV URL imports (`csv_url` + `POST /api/v1/datasets/preview-url`)
- Persistent Dataset Imports (`POST /api/v1/datasets/import`)
- Multi-Sector Dataset Library (`dataset_id` + `GET /api/v1/datasets`)
"""

import json
from typing import Any

from flask import current_app, request

from app.auth.decorators import get_current_user_id
from app.errors.exceptions import ValidationAPIError
from app.services.prediction_service import PredictionService
from app.utils.responses import success_response


def _parse_float_param(value: Any, name: str, default: float) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValidationAPIError(
            f"Invalid '{name}' parameter.",
            details={name: "Must be a numeric value."},
        ) from None


def _parse_int_param(value: Any, name: str, default: int) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValidationAPIError(
            f"Invalid '{name}' parameter.",
            details={name: "Must be an integer value."},
        ) from None


def list_datasets():
    user_id = get_current_user_id()
    service = PredictionService()
    datasets = service.list_datasets(user_id=user_id)
    sectors = service.list_sectors(datasets)
    return success_response(
        data={
            "datasets": datasets,
            "sectors": sectors,
            "count": len(datasets),
        },
        message="Dataset library retrieved successfully",
        status_code=200,
    )


def get_dataset(dataset_id: str):
    user_id = get_current_user_id()
    service = PredictionService()
    dataset = service.get_dataset_details(dataset_id, user_id=user_id)
    return success_response(
        data=dataset,
        message="Dataset metadata and preview retrieved successfully",
        status_code=200,
    )


def delete_dataset(dataset_id: str):
    user_id = get_current_user_id()
    service = PredictionService()
    deleted = service.delete_dataset(dataset_id, user_id=user_id)
    return success_response(
        data=deleted,
        message="Imported dataset removed from library successfully",
        status_code=200,
    )


def preview_url():
    if not request.is_json:
        raise ValidationAPIError(
            "Request body must be valid JSON containing 'csv_url'.",
            details={"csv_url": "Send a JSON body with 'csv_url'."},
        )
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ValidationAPIError(
            "Request body must be a JSON object.",
            details={"body": "Expected a JSON object."},
        )
    csv_url = payload.get("csv_url") or payload.get("url")
    if not isinstance(csv_url, str) or not csv_url.strip():
        raise ValidationAPIError(
            "A non-empty 'csv_url' parameter is required.",
            details={"csv_url": "Provide a public HTTP/HTTPS link to a CSV file."},
        )

    service = PredictionService()
    preview_data = service.preview_csv_url(csv_url.strip())
    return success_response(
        data=preview_data,
        message="Remote CSV validated and previewed successfully",
        status_code=200,
    )


def import_dataset():
    max_bytes = int(current_app.config.get("MAX_CONTENT_LENGTH", 25 * 1024 * 1024))
    if request.content_length is not None and request.content_length > max_bytes:
        raise ValidationAPIError(
            "Uploaded payload exceeds the maximum allowed size.",
            details={"max_size_bytes": max_bytes},
        )

    csv_bytes: bytes | None = None
    csv_text: str | None = None
    csv_url: str | None = None
    filename = "imported.csv"

    if request.files and "file" in request.files:
        uploaded = request.files["file"]
        filename = (uploaded.filename or "").strip()
        if not filename:
            raise ValidationAPIError(
                "Uploaded file is missing a filename.",
                details={"file": "Provide a valid .csv file."},
            )
        csv_bytes = uploaded.read(max_bytes + 1)
        if len(csv_bytes) > max_bytes:
            raise ValidationAPIError(
                "Uploaded CSV file exceeds the maximum allowed size.",
                details={"max_size_bytes": max_bytes},
            )
        params: dict[str, Any] = request.form.to_dict()
    elif request.is_json:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValidationAPIError(
                "Request body must be a JSON object.",
                details={"body": "Expected a JSON object."},
            )
        params = payload
        if isinstance(payload.get("csv_url") or payload.get("url"), str) and (
            payload.get("csv_url") or payload.get("url")
        ).strip():
            csv_url = (payload.get("csv_url") or payload.get("url")).strip()
        elif isinstance(payload.get("csv_text"), str) and payload["csv_text"].strip():
            csv_text = payload["csv_text"]
            if isinstance(payload.get("filename"), str) and payload["filename"].strip():
                filename = payload["filename"].strip()
        else:
            raise ValidationAPIError(
                "Missing dataset content. Upload a 'file' or provide 'csv_url' or 'csv_text'.",
                details={"dataset": "Provide a CSV file or public CSV URL."},
            )
    else:
        raise ValidationAPIError(
            "Unsupported request format for dataset import.",
            details={"dataset": "Upload a CSV file or send JSON with 'csv_url'."},
        )

    name = str(params.get("name") or "").strip()
    sector = str(params.get("sector") or "Other / Custom").strip()
    description = str(params.get("description") or "").strip()
    target_column = str(params.get("target_column") or "").strip()
    task_type = str(params.get("task_type") or "auto").strip()

    service = PredictionService()
    created = service.import_dataset(
        name=name,
        sector=sector,
        description=description,
        target_column=target_column,
        task_type=task_type,
        csv_bytes=csv_bytes,
        csv_text=csv_text,
        csv_url=csv_url,
        filename=filename,
        user_id=get_current_user_id(),
    )
    return success_response(
        data=created,
        message="Dataset imported and persisted to library successfully",
        status_code=201,
    )


def _extract_source_and_target():
    max_bytes = int(current_app.config.get("MAX_CONTENT_LENGTH", 25 * 1024 * 1024))
    if request.content_length is not None and request.content_length > max_bytes:
        raise ValidationAPIError(
            "Uploaded payload exceeds the maximum allowed size.",
            details={"max_size_bytes": max_bytes},
        )

    csv_bytes: bytes | None = None
    csv_text: str | None = None
    csv_url: str | None = None
    dataset_id: str | None = None
    filename = "dataset.csv"

    if request.files and "file" in request.files:
        uploaded = request.files["file"]
        filename = (uploaded.filename or "").strip()
        if not filename:
            raise ValidationAPIError(
                "Uploaded file is missing a filename.",
                details={"file": "Provide a valid .csv file."},
            )
        csv_bytes = uploaded.read(max_bytes + 1)
        if len(csv_bytes) > max_bytes:
            raise ValidationAPIError(
                "Uploaded CSV file exceeds the maximum allowed size.",
                details={"max_size_bytes": max_bytes},
            )
        params: dict[str, Any] = request.form.to_dict()
    elif request.is_json:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValidationAPIError(
                "Request body must be a JSON object.",
                details={"body": "Expected a JSON object."},
            )
        params = payload

        if isinstance(payload.get("dataset_id"), str) and payload["dataset_id"].strip():
            dataset_id = payload["dataset_id"].strip()
        elif isinstance(payload.get("csv_url") or payload.get("url"), str) and (
            payload.get("csv_url") or payload.get("url")
        ).strip():
            csv_url = (payload.get("csv_url") or payload.get("url")).strip()
        else:
            raw_csv = payload.get("csv_text") or payload.get("csv_content")
            if not isinstance(raw_csv, str) or not raw_csv.strip():
                raise ValidationAPIError(
                    "Missing dataset source. Provide a 'file' upload, 'csv_text', 'csv_url', or 'dataset_id'.",
                    details={
                        "dataset": "Provide one of: file, csv_text, csv_url, or dataset_id."
                    },
                )
            if len(raw_csv.encode("utf-8")) > max_bytes:
                raise ValidationAPIError(
                    "CSV dataset exceeds the maximum allowed size.",
                    details={"max_size_bytes": max_bytes},
                )
            csv_text = raw_csv
            if isinstance(payload.get("filename"), str) and payload["filename"].strip():
                filename = payload["filename"].strip()
    elif request.form:
        params = request.form.to_dict()
        if isinstance(params.get("dataset_id"), str) and params["dataset_id"].strip():
            dataset_id = params["dataset_id"].strip()
        elif isinstance(params.get("csv_url"), str) and params["csv_url"].strip():
            csv_url = params["csv_url"].strip()
        else:
            raise ValidationAPIError(
                "Missing CSV dataset. Upload a 'file' or specify 'csv_url' or 'dataset_id'.",
                details={"file": "Dataset source is required."},
            )
    else:
        raise ValidationAPIError(
            "Unsupported request format. Upload a CSV file via multipart/form-data ('file') or send JSON with 'csv_text', 'csv_url', or 'dataset_id'.",
            details={"file": "CSV dataset input is required."},
        )

    target_column = params.get("target_column")
    if not isinstance(target_column, str) or not target_column.strip():
        raise ValidationAPIError(
            "The 'target_column' parameter is required.",
            details={"target_column": "Specify the name of the column to predict."},
        )

    return params, target_column, csv_bytes, csv_text, csv_url, dataset_id, filename


def _parse_input_record_param(params: dict[str, Any]) -> dict[str, Any] | None:
    raw_input_record = params.get("input_record")
    if isinstance(raw_input_record, dict):
        return raw_input_record
    if isinstance(raw_input_record, str) and raw_input_record.strip():
        try:
            parsed_rec = json.loads(raw_input_record)
            if isinstance(parsed_rec, dict):
                return parsed_rec
        except Exception:
            pass
        raise ValidationAPIError(
            "Invalid 'input_record' parameter. Expected a JSON object.",
            details={"input_record": "Provide a valid JSON key-value object of feature inputs."},
        )
    return None


def _parse_model_type_param(params: dict[str, Any]) -> str | None:
    raw_model_type = params.get("model_type")
    if raw_model_type is not None and not isinstance(raw_model_type, str):
        raise ValidationAPIError(
            "Invalid 'model_type' parameter.",
            details={"model_type": "Provide a valid model identifier string."},
        )
    return raw_model_type.strip() if isinstance(raw_model_type, str) and raw_model_type.strip() else None


def run_prediction():
    (
        params,
        target_column,
        csv_bytes,
        csv_text,
        csv_url,
        dataset_id,
        filename,
    ) = _extract_source_and_target()

    sector = params.get("sector")
    task_type = str(params.get("task_type", "auto") or "auto")
    model_type = _parse_model_type_param(params)
    test_size = _parse_float_param(params.get("test_size"), "test_size", 0.2)
    random_seed = _parse_int_param(params.get("random_seed"), "random_seed", 42)
    max_predictions = _parse_int_param(
        params.get("max_predictions"), "max_predictions", 25
    )
    input_record = _parse_input_record_param(params)

    service = PredictionService()
    result = service.run_prediction(
        target_column=target_column,
        csv_bytes=csv_bytes,
        csv_text=csv_text,
        csv_url=csv_url,
        dataset_id=dataset_id,
        sector=sector,
        filename=filename,
        task_type=task_type,
        model_type=model_type,
        test_size=test_size,
        random_seed=random_seed,
        max_predictions=max_predictions,
        input_record=input_record,
        user_id=get_current_user_id(),
    )

    return success_response(
        data=result,
        message="Model trained and predictions generated successfully",
        status_code=200,
    )


def run_benchmark():
    (
        params,
        target_column,
        csv_bytes,
        csv_text,
        csv_url,
        dataset_id,
        filename,
    ) = _extract_source_and_target()

    sector = params.get("sector")
    task_type = str(params.get("task_type", "auto") or "auto")
    test_size = _parse_float_param(params.get("test_size"), "test_size", 0.2)
    random_seed = _parse_int_param(params.get("random_seed"), "random_seed", 42)
    cv_folds = _parse_int_param(params.get("cv_folds"), "cv_folds", 5)

    raw_enable_cv = params.get("enable_cv", True)
    if isinstance(raw_enable_cv, bool):
        enable_cv = raw_enable_cv
    elif isinstance(raw_enable_cv, str):
        enable_cv = raw_enable_cv.strip().lower() not in {"false", "0", "no"}
    else:
        enable_cv = bool(raw_enable_cv)

    raw_candidates = params.get("candidate_models")
    candidate_models: list[str] | None = None
    if raw_candidates is not None:
        if isinstance(raw_candidates, list):
            candidate_models = [str(c) for c in raw_candidates]
        elif isinstance(raw_candidates, str):
            try:
                parsed = json.loads(raw_candidates)
                if isinstance(parsed, list):
                    candidate_models = [str(c) for c in parsed]
            except Exception:
                candidate_models = [c.strip() for c in raw_candidates.split(",") if c.strip()]
        else:
            raise ValidationAPIError(
                "Invalid 'candidate_models' parameter.",
                details={"candidate_models": "Provide a JSON array of model identifiers."},
            )

    service = PredictionService()
    result = service.run_benchmark(
        target_column=target_column,
        csv_bytes=csv_bytes,
        csv_text=csv_text,
        csv_url=csv_url,
        dataset_id=dataset_id,
        sector=sector,
        filename=filename,
        task_type=task_type,
        test_size=test_size,
        random_seed=random_seed,
        cv_folds=cv_folds,
        candidate_models=candidate_models,
        enable_cv=enable_cv,
        user_id=get_current_user_id(),
    )

    return success_response(
        data=result,
        message="Fair model benchmark completed successfully",
        status_code=200,
    )


def _parse_pagination_and_sector_args() -> tuple[int, int, str | None]:
    """Validate common page, limit, and optional sector query parameters."""
    page = _parse_int_param(request.args.get("page"), "page", 1)
    if page < 1:
        raise ValidationAPIError(
            "Invalid 'page' parameter.",
            details={"page": "Page must be an integer >= 1."},
        )

    limit = _parse_int_param(request.args.get("limit"), "limit", 20)
    if limit < 1 or limit > 100:
        raise ValidationAPIError(
            "Invalid 'limit' parameter.",
            details={"limit": "Limit must be an integer between 1 and 100."},
        )

    sector = request.args.get("sector")
    if sector is not None:
        sector = sector.strip() or None
    return page, limit, sector


def list_prediction_history():
    page, limit, sector = _parse_pagination_and_sector_args()
    user_id = get_current_user_id()
    service = PredictionService()
    items, meta = service.list_prediction_history(
        page=page, limit=limit, sector=sector, user_id=user_id
    )
    return success_response(
        data=items,
        message="Prediction history retrieved successfully",
        meta=meta,
        status_code=200,
    )


def get_prediction_history_record(prediction_id: str):
    user_id = get_current_user_id()
    service = PredictionService()
    record = service.get_prediction_record(prediction_id, user_id=user_id)
    return success_response(
        data=record,
        message="Prediction record retrieved successfully",
        status_code=200,
    )


def delete_prediction_history_record(prediction_id: str):
    user_id = get_current_user_id()
    service = PredictionService()
    service.delete_prediction_record(prediction_id, user_id=user_id)
    return success_response(
        data={"prediction_id": prediction_id, "deleted": True},
        message="Prediction record deleted successfully",
        status_code=200,
    )


def clear_prediction_history():
    sector = request.args.get("sector")
    if sector is not None:
        sector = sector.strip() or None

    user_id = get_current_user_id()
    service = PredictionService()
    deleted_count = service.clear_prediction_history(sector=sector, user_id=user_id)
    return success_response(
        data={"deleted_count": deleted_count},
        message=f"Cleared {deleted_count} prediction history record(s)",
        status_code=200,
    )


def list_benchmarks():
    page, limit, sector = _parse_pagination_and_sector_args()
    user_id = get_current_user_id()
    service = PredictionService()
    items, meta = service.list_benchmarks(
        page=page, limit=limit, sector=sector, user_id=user_id
    )
    return success_response(
        data=items,
        message="Benchmark history retrieved successfully",
        meta=meta,
        status_code=200,
    )


def get_benchmark_record(benchmark_id: str):
    user_id = get_current_user_id()
    service = PredictionService()
    record = service.get_benchmark_record(benchmark_id, user_id=user_id)
    return success_response(
        data=record,
        message="Benchmark record retrieved successfully",
        status_code=200,
    )


def delete_benchmark_record(benchmark_id: str):
    user_id = get_current_user_id()
    service = PredictionService()
    service.delete_benchmark_record(benchmark_id, user_id=user_id)
    return success_response(
        data={"benchmark_id": benchmark_id, "deleted": True},
        message="Benchmark record deleted successfully",
        status_code=200,
    )


def run_xai_stability():
    (
        params,
        target_column,
        csv_bytes,
        csv_text,
        csv_url,
        dataset_id,
        filename,
    ) = _extract_source_and_target()

    sector = params.get("sector")
    task_type = str(params.get("task_type", "auto") or "auto")
    model_type = _parse_model_type_param(params)
    test_size = _parse_float_param(params.get("test_size"), "test_size", 0.2)
    random_seed = _parse_int_param(params.get("random_seed"), "random_seed", 42)
    n_seeds = _parse_int_param(params.get("n_seeds"), "n_seeds", 3)
    top_k = _parse_int_param(params.get("top_k"), "top_k", 5)
    input_record = _parse_input_record_param(params)

    service = PredictionService()
    result = service.run_xai_stability_diagnostic(
        target_column=target_column,
        csv_bytes=csv_bytes,
        csv_text=csv_text,
        csv_url=csv_url,
        dataset_id=dataset_id,
        sector=sector,
        filename=filename,
        task_type=task_type,
        model_type=model_type,
        test_size=test_size,
        random_seed=random_seed,
        input_record=input_record,
        n_seeds=n_seeds,
        top_k=top_k,
        user_id=get_current_user_id(),
    )
    return success_response(
        data=result,
        message="Explainability stability diagnostic completed",
        status_code=200,
    )
